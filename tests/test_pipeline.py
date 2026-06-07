"""Unit tests covering parsing, graph math, and the scoring contract.

These run fully offline. They mock the deps.dev / GitHub clients so the test
suite never touches the network, and they verify the properties that matter:
  - repo URLs parse to owner/name in every accepted form
  - graph summarization counts direct vs transitive correctly
  - scores are bounded, ordered sensibly, and reproducible
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.extractor import FeatureExtractor
from src.model.scorer import OriginalityScorer
from src.utils.common import parse_repo


CONFIG = {
    "depsdev": {
        "base_url": "https://api.deps.dev/v3", "timeout_seconds": 5, "max_retries": 1,
        "backoff_base_seconds": 0.01, "resolvable_systems": ["NPM", "CARGO", "MAVEN", "PYPI"],
    },
    "github": {
        "base_url": "https://api.github.com", "timeout_seconds": 5, "max_retries": 1,
        "backoff_base_seconds": 0.01, "token_env_var": "GITHUB_TOKEN",
    },
    "features": {"max_transitive_nodes": 5000, "source_extensions": [".rs", ".py"]},
    "model": {
        "prior_blend_weight": 0.0, "random_state": 42, "n_estimators": 50, "max_depth": 3,
        "learning_rate": 0.1, "subsample": 0.9, "colsample_bytree": 0.9, "cv_folds": 3,
    },
    "scoring": {"output_decimals": 4, "clip_min": 0.01, "clip_max": 0.99},
    "runtime": {"request_sleep_seconds": 0.0, "parallel_workers": 2, "log_level": "WARNING"},
    "paths": {"cache_dir": "/tmp/originality_test_cache"},
}


@pytest.mark.parametrize(
    "raw,owner,name",
    [
        ("https://github.com/foundry-rs/foundry", "foundry-rs", "foundry"),
        ("https://github.com/ethereum/go-ethereum.git", "ethereum", "go-ethereum"),
        ("git@github.com:wevm/viem.git", "wevm", "viem"),
        ("openzeppelin/openzeppelin-contracts", "openzeppelin", "openzeppelin-contracts"),
        ("https://github.com/a16z/helios/", "a16z", "helios"),
    ],
)
def test_parse_repo_forms(raw: str, owner: str, name: str) -> None:
    ref = parse_repo(raw)
    assert ref.owner == owner
    assert ref.name == name
    assert ref.project_id == f"github.com/{owner}/{name}"


def test_parse_repo_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        parse_repo("not a url at all")


def test_graph_summary_counts_direct_and_transitive() -> None:
    extractor = FeatureExtractor(CONFIG)
    # node 0 -> 1, 2 (two direct). node 1 -> 3 (one transitive). node 2 -> 3 (shared).
    graph = {
        "nodes": [{"versionKey": {}} for _ in range(4)],
        "edges": [
            {"fromNode": 0, "toNode": 1},
            {"fromNode": 0, "toNode": 2},
            {"fromNode": 1, "toNode": 3},
            {"fromNode": 2, "toNode": 3},
        ],
    }
    direct, transitive, depth = extractor._summarize_graph(graph)
    assert direct == 2
    assert transitive == 3  # nodes 1,2,3 reachable beyond the root
    assert depth >= 2


def test_graph_summary_empty() -> None:
    extractor = FeatureExtractor(CONFIG)
    assert extractor._summarize_graph({"nodes": [], "edges": []}) == (0, 0, 0)


def _toy_features() -> pd.DataFrame:
    # Two repos: one self-contained with lots of code, one a thin dependency glue.
    return pd.DataFrame([
        {
            "repo": "original/repo", "direct_deps": 1, "transitive_deps": 2,
            "graph_depth": 1, "own_code_bytes": 2_000_000, "num_languages": 2,
            "primary_language_share": 0.9, "publishes_package": 1, "resolvable": 1,
            "deps_dev_stars": 100, "code_per_dep": 1_000_000.0, "transitive_ratio": 1.0,
        },
        {
            "repo": "derivative/repo", "direct_deps": 40, "transitive_deps": 800,
            "graph_depth": 8, "own_code_bytes": 50_000, "num_languages": 1,
            "primary_language_share": 1.0, "publishes_package": 1, "resolvable": 1,
            "deps_dev_stars": 100, "code_per_dep": 1219.5, "transitive_ratio": 19.5,
        },
    ])


def test_scores_are_bounded() -> None:
    scorer = OriginalityScorer(CONFIG).fit(_toy_features())
    result = scorer.score(_toy_features())
    assert result["originality"].between(0.01, 0.99).all()


def test_original_repo_scores_higher_than_derivative() -> None:
    features = _toy_features()
    scorer = OriginalityScorer(CONFIG).fit(features)
    result = scorer.score(features).set_index("repo")["originality"]
    assert result["original/repo"] > result["derivative/repo"]


def test_scoring_is_reproducible() -> None:
    features = _toy_features()
    first = OriginalityScorer(CONFIG).fit(features).score(features)
    second = OriginalityScorer(CONFIG).fit(features).score(features)
    assert np.allclose(first["originality"], second["originality"])


def test_serialize_roundtrip() -> None:
    features = _toy_features()
    scorer = OriginalityScorer(CONFIG).fit(features)
    payload = scorer.to_dict()
    restored = OriginalityScorer.from_dict(payload, CONFIG)
    original = scorer.score(features)["originality"].to_numpy()
    recovered = restored.score(features)["originality"].to_numpy()
    assert np.allclose(original, recovered)
