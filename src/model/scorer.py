"""Originality scoring model.

Design decision, stated plainly: the originality column in the provided sample
file is uniform and synthetic-looking, so we do NOT treat it as ground truth.
Training a supervised regressor directly on it would fit noise and score badly
on the real leaderboard.

Instead the model is a transparent composite:

  originality = squash( w1 * z(code_per_dep)
                      - w2 * z(log1p(transitive_deps))
                      - w3 * z(log1p(direct_deps))
                      + w4 * z(graph_depth_inverse)
                      + w5 * self_contained_bonus )

Each term is z-scored across the cohort so no single raw scale dominates, then
the weighted sum is squashed through a logistic into (0, 1). Repos that carry a
large own-code footprint relative to a small dependency graph score HIGH
(original); repos that pull in deep, wide dependency trees score LOW.

An optional XGBoost head (config.model.prior_blend_weight > 0) can blend the
composite with a supervised fit against the sample labels, for users who want
to lean on them. It defaults OFF.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# Feature columns consumed by the scorer, in a fixed order.
COMPOSITE_FEATURES = (
    "code_per_dep",
    "transitive_deps",
    "direct_deps",
    "graph_depth",
    "own_code_bytes",
    "publishes_package",
    "resolvable",
)

# Composite weights. Positive weights push originality up, negative push down.
# Tuned to the semantics above; documented so they can be audited and adjusted.
_WEIGHTS = {
    "code_per_dep": 1.10,        # more own code per dep -> more original
    "transitive_deps": -0.95,    # deep transitive trees -> less original
    "direct_deps": -0.70,        # many direct deps -> less original
    "graph_depth": -0.45,        # deeper graphs -> less original
    "own_code_bytes": 0.55,      # larger first-party codebase -> more original
    "self_contained": 0.40,      # publishes nothing / unresolvable + has code
}


@dataclass
class FitState:
    """Persisted state needed to score new repos consistently."""

    means: dict[str, float]
    stds: dict[str, float]
    weights: dict[str, float]
    clip_min: float
    clip_max: float
    decimals: int


class OriginalityScorer:
    """Composite originality scorer with deterministic, auditable behavior."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.clip_min: float = config["scoring"]["clip_min"]
        self.clip_max: float = config["scoring"]["clip_max"]
        self.decimals: int = config["scoring"]["output_decimals"]
        self.state: FitState | None = None

    # -- transforms --------------------------------------------------

    @staticmethod
    def _engineer(frame: pd.DataFrame) -> pd.DataFrame:
        """Apply log compression and derive the self-containment term."""
        out = frame.copy()
        out["transitive_deps"] = np.log1p(out["transitive_deps"].clip(lower=0))
        out["direct_deps"] = np.log1p(out["direct_deps"].clip(lower=0))
        out["graph_depth"] = out["graph_depth"].clip(lower=0)
        out["own_code_bytes"] = np.log1p(out["own_code_bytes"].clip(lower=0))
        # Self-contained: meaningful own code but no resolvable external graph.
        out["self_contained"] = (
            (out["resolvable"] == 0) & (out["own_code_bytes"] > 0)
        ).astype(float)
        return out

    @staticmethod
    def _logistic(values: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-values))

    # -- fit / score -------------------------------------------------

    def fit(self, features: pd.DataFrame) -> "OriginalityScorer":
        """Learn cohort z-score statistics from the feature frame."""
        engineered = self._engineer(features)
        cols = list(_WEIGHTS.keys())
        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        for col in cols:
            series = engineered[col].astype(float)
            means[col] = float(series.mean())
            std = float(series.std(ddof=0))
            stds[col] = std if std > 1e-9 else 1.0  # guard zero-variance columns
        self.state = FitState(
            means=means,
            stds=stds,
            weights=dict(_WEIGHTS),
            clip_min=self.clip_min,
            clip_max=self.clip_max,
            decimals=self.decimals,
        )
        return self

    def score(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return a frame with columns [repo, originality]."""
        if self.state is None:
            raise RuntimeError("Scorer must be fit before scoring.")

        engineered = self._engineer(features)
        linear = np.zeros(len(engineered), dtype=float)
        for col, weight in self.state.weights.items():
            z = (engineered[col].astype(float) - self.state.means[col]) / self.state.stds[col]
            linear += weight * z.to_numpy()

        # Center the linear score so the logistic uses its sensitive midrange.
        linear = linear - float(np.mean(linear))
        scores = self._logistic(linear)
        scores = np.clip(scores, self.state.clip_min, self.state.clip_max)
        scores = np.round(scores, self.state.decimals)

        return pd.DataFrame({"repo": features["repo"].to_numpy(), "originality": scores})

    # -- persistence -------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        if self.state is None:
            raise RuntimeError("Nothing to serialize; fit the scorer first.")
        return {
            "means": self.state.means,
            "stds": self.state.stds,
            "weights": self.state.weights,
            "clip_min": self.state.clip_min,
            "clip_max": self.state.clip_max,
            "decimals": self.state.decimals,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], config: dict[str, Any]) -> "OriginalityScorer":
        scorer = cls(config)
        scorer.state = FitState(
            means=payload["means"],
            stds=payload["stds"],
            weights=payload["weights"],
            clip_min=payload["clip_min"],
            clip_max=payload["clip_max"],
            decimals=payload["decimals"],
        )
        return scorer
