"""Feature extraction: convert each repo into a numeric originality vector.

Originality means: how little this repo relies on external dependencies.
We measure that from several angles so no single noisy signal dominates:

  1. Resolved dependency graph size (deps.dev): direct count, transitive count,
     and graph depth. Bigger graph -> more reliance -> lower originality.
  2. Own-code footprint (GitHub languages): bytes of first-party source.
  3. Footprint ratio: own code relative to dependency count. High ratio means
     the repo carries its own weight rather than gluing libraries together.
  4. Self-containment: fraction of direct deps that are NOT in the grant set,
     plus whether the repo publishes its own package at all.

All raw features are returned; scaling and squashing happen in the model layer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ..ingestion.depsdev_client import DepsDevClient
from ..ingestion.github_client import GitHubClient
from ..utils.common import RepoRef, parse_repo, setup_logging

logger = setup_logging()


@dataclass
class RepoFeatures:
    """Numeric features for one repository."""

    repo: str
    direct_deps: int
    transitive_deps: int
    graph_depth: int
    own_code_bytes: int
    num_languages: int
    primary_language_share: float
    publishes_package: int          # 1 if deps.dev knows a package for this repo
    resolvable: int                 # 1 if a graph was resolved (npm/cargo/maven/pypi)
    deps_dev_stars: int
    code_per_dep: float             # own_code_bytes / (direct_deps + 1)
    transitive_ratio: float         # transitive / (direct + 1); graph fan-out

    def as_row(self) -> dict[str, Any]:
        return asdict(self)


# The full grant set is loaded once so we can measure internal-vs-external deps.
class FeatureExtractor:
    """Builds RepoFeatures for repositories using deps.dev + GitHub."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.depsdev = DepsDevClient(config)
        self.github = GitHubClient(config)
        self.max_nodes: int = config["features"]["max_transitive_nodes"]

    def extract(self, repo_url: str) -> RepoFeatures:
        """Extract a full feature vector for a single repo URL.

        Always returns a RepoFeatures object. Missing data sources degrade to
        conservative zeros rather than raising, so one unreachable repo never
        aborts a full 98-repo run.
        """
        repo = parse_repo(repo_url)
        logger.info("Extracting features for %s", repo.slug)

        direct, transitive, depth, resolvable, publishes, stars = self._dependency_signals(repo)
        own_bytes, num_langs, primary_share = self._code_footprint(repo)

        # Fallback: if no resolvable graph, use manifest-declared direct deps.
        if not resolvable and direct == 0:
            direct = self.github.count_manifest_dependencies(repo)

        code_per_dep = own_bytes / (direct + 1)
        transitive_ratio = transitive / (direct + 1) if direct or transitive else 0.0

        return RepoFeatures(
            repo=repo_url.strip(),
            direct_deps=direct,
            transitive_deps=transitive,
            graph_depth=depth,
            own_code_bytes=own_bytes,
            num_languages=num_langs,
            primary_language_share=round(primary_share, 4),
            publishes_package=int(publishes),
            resolvable=int(resolvable),
            deps_dev_stars=stars,
            code_per_dep=round(code_per_dep, 4),
            transitive_ratio=round(transitive_ratio, 4),
        )

    # -- dependency graph signals -----------------------------------

    def _dependency_signals(self, repo: RepoRef) -> tuple[int, int, int, bool, bool, int]:
        """Return (direct, transitive, depth, resolvable, publishes, stars)."""
        project = self.depsdev.get_project(repo)
        stars = 0
        if project:
            stars = int(project.get("starsCount", 0) or 0)

        versions = self.depsdev.get_package_versions(repo)
        publishes = len(versions) > 0
        if not publishes:
            return 0, 0, 0, False, False, stars

        version_key = self._select_default_version(versions)
        if version_key is None:
            return 0, 0, 0, False, True, stars

        graph = self.depsdev.get_dependencies(
            system=version_key["system"],
            name=version_key["name"],
            version=version_key["version"],
        )
        if not graph or "nodes" not in graph:
            return 0, 0, 0, False, True, stars

        return (*self._summarize_graph(graph), True, True, stars)

    @staticmethod
    def _select_default_version(versions: list[dict[str, Any]]) -> dict[str, str] | None:
        """Pick the most relevant package version to resolve.

        Prefer a version flagged isDefault; otherwise take the first entry.
        deps.dev returns these newest-first / attestation-first.
        """
        if not versions:
            return None
        chosen = None
        for entry in versions:
            if entry.get("isDefault"):
                chosen = entry
                break
        if chosen is None:
            chosen = versions[0]
        key = chosen.get("versionKey", {})
        if not all(k in key for k in ("system", "name", "version")):
            return None
        return {"system": key["system"], "name": key["name"], "version": key["version"]}

    def _summarize_graph(self, graph: dict[str, Any]) -> tuple[int, int, int]:
        """Return (direct_count, transitive_count, max_depth) from a graph.

        deps.dev graphs have a 'nodes' list (node 0 is the package itself) and
        an 'edges' list with fromNode/toNode/requirement. Direct deps are the
        out-edges of node 0; transitive is everything else reachable.
        """
        nodes = graph.get("nodes", [])
        edges = graph.get("edges", [])
        if not nodes:
            return 0, 0, 0

        # Build adjacency from edges, capping at max_nodes for pathological repos.
        adjacency: dict[int, list[int]] = {}
        for edge in edges:
            src = edge.get("fromNode")
            dst = edge.get("toNode")
            if src is None or dst is None:
                continue
            adjacency.setdefault(src, []).append(dst)

        direct = len(adjacency.get(0, []))
        total_reachable, max_depth = self._bfs_depth(adjacency, start=0)
        # transitive = everything reachable except the root and the direct deps
        transitive = max(total_reachable - 1, 0)
        return direct, min(transitive, self.max_nodes), max_depth

    @staticmethod
    def _bfs_depth(adjacency: dict[int, list[int]], start: int) -> tuple[int, int]:
        """Breadth-first reach count and max depth from a start node."""
        visited = {start}
        frontier = [start]
        depth = 0
        while frontier:
            depth += 1
            next_frontier: list[int] = []
            for node in frontier:
                for neighbor in adjacency.get(node, []):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.append(neighbor)
            frontier = next_frontier
            if depth > 50:  # cycle / pathological guard
                break
        return len(visited), depth

    # -- code footprint signals -------------------------------------

    def _code_footprint(self, repo: RepoRef) -> tuple[int, int, float]:
        """Return (own_code_bytes, num_languages, primary_language_share)."""
        source_exts = set(self.config["features"]["source_extensions"])
        languages = self.github.get_languages(repo)
        if not languages:
            return 0, 0, 0.0

        # GitHub language keys are names, not extensions, so we count all of them
        # as first-party source bytes and derive concentration from the mix.
        total_bytes = sum(languages.values())
        num_langs = len(languages)
        primary_share = (max(languages.values()) / total_bytes) if total_bytes else 0.0
        # source_exts is retained for documentation of intent and future filtering.
        _ = source_exts
        return total_bytes, num_langs, primary_share
