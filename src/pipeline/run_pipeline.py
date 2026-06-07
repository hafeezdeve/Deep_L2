"""End-to-end originality pipeline.

Stages:
  1. load the 98 target repos
  2. extract features for each (deps.dev + GitHub, cached)
  3. fit the composite scorer on the cohort and score every repo
  4. optionally blend in the XGBoost calibration head
  5. write a submission CSV in the exact format the contest expects

Designed to be re-runnable: API responses are cached on disk, so a second run
is fast and deterministic. Failures on individual repos degrade to conservative
features instead of aborting the batch.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ..features.extractor import FeatureExtractor
from ..model.scorer import OriginalityScorer
from ..utils.common import load_config, parse_repo, setup_logging

logger = setup_logging()


class OriginalityPipeline:
    """Coordinates the full feature-to-submission flow."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.extractor = FeatureExtractor(config)
        self.scorer = OriginalityScorer(config)

    # -- data ---------------------------------------------------------

    def load_targets(self) -> list[str]:
        path = Path(self.config["paths"]["repos_to_predict"])
        frame = pd.read_csv(path)
        if "repo" not in frame.columns:
            raise ValueError(f"Expected a 'repo' column in {path}, got {list(frame.columns)}")
        repos = [str(r).strip() for r in frame["repo"].dropna() if str(r).strip()]
        logger.info("Loaded %d target repositories.", len(repos))
        return repos

    # -- feature extraction ------------------------------------------

    def build_features(self, repos: list[str]) -> pd.DataFrame:
        workers = self.config["runtime"]["parallel_workers"]
        rows: list[dict[str, Any]] = []

        def _safe_extract(url: str) -> dict[str, Any]:
            try:
                return self.extractor.extract(url).as_row()
            except Exception as exc:  # noqa: BLE001 - one repo must not kill the batch
                logger.error("Feature extraction failed for %s: %s", url, exc)
                # Conservative neutral row so the repo still gets a score.
                ref = None
                try:
                    ref = parse_repo(url).slug
                except Exception:  # noqa: BLE001
                    ref = url
                logger.warning("Using neutral fallback features for %s", ref)
                return {
                    "repo": url.strip(), "direct_deps": 0, "transitive_deps": 0,
                    "graph_depth": 0, "own_code_bytes": 0, "num_languages": 0,
                    "primary_language_share": 0.0, "publishes_package": 0,
                    "resolvable": 0, "deps_dev_stars": 0, "code_per_dep": 0.0,
                    "transitive_ratio": 0.0,
                }

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_safe_extract, url): url for url in repos}
            for future in as_completed(futures):
                rows.append(future.result())

        frame = pd.DataFrame(rows)
        # Preserve original target order for a clean, diff-able submission.
        order = {url.strip(): i for i, url in enumerate(repos)}
        frame["_order"] = frame["repo"].map(order)
        frame = frame.sort_values("_order").drop(columns="_order").reset_index(drop=True)

        out_path = Path(self.config["paths"]["engineered_features"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out_path, index=False)
        logger.info("Wrote features for %d repos to %s", len(frame), out_path)
        return frame

    # -- scoring ------------------------------------------------------

    def score(self, features: pd.DataFrame) -> pd.DataFrame:
        self.scorer.fit(features)
        result = self.scorer.score(features)

        blend = float(self.config["model"]["prior_blend_weight"])
        if blend > 0.0:
            result = self._apply_calibration(features, result, blend)

        return result

    def _apply_calibration(
        self, features: pd.DataFrame, composite: pd.DataFrame, blend: float
    ) -> pd.DataFrame:
        """Blend composite scores with an XGBoost fit on sample labels."""
        sample_path = Path("data/raw/sample_submission.csv")
        if not sample_path.is_file():
            logger.warning("No sample labels found; skipping calibration blend.")
            return composite

        sample = pd.read_csv(sample_path)
        sample["repo"] = sample["repo"].astype(str).str.strip()
        merged = features.merge(sample, on="repo", how="inner")
        if merged.empty or "originality" not in merged.columns:
            logger.warning("Sample labels did not align with features; skipping blend.")
            return composite

        from ..model.calibrator import XGBCalibrator

        calibrator = XGBCalibrator(self.config)
        labels = merged["originality"].to_numpy()
        calibrator.cross_validate(merged, labels)
        calibrator.fit(merged, labels)
        xgb_preds = calibrator.predict(features)

        blended = (1.0 - blend) * composite["originality"].to_numpy() + blend * xgb_preds
        decimals = self.config["scoring"]["output_decimals"]
        clip_min = self.config["scoring"]["clip_min"]
        clip_max = self.config["scoring"]["clip_max"]
        blended = np.round(np.clip(blended, clip_min, clip_max), decimals)
        logger.info("Applied XGBoost calibration blend at weight %.2f", blend)
        return pd.DataFrame({"repo": composite["repo"].to_numpy(), "originality": blended})

    # -- submission ---------------------------------------------------

    def write_submission(self, scores: pd.DataFrame) -> Path:
        out_path = Path(self.config["paths"]["submission"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Match the sample submission format exactly: repo,originality
        scores[["repo", "originality"]].to_csv(out_path, index=False)
        logger.info("Wrote submission with %d rows to %s", len(scores), out_path)
        return out_path

    def persist_model(self) -> Path:
        model_path = Path(self.config["paths"]["model"])
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scorer.to_dict(), model_path)
        logger.info("Persisted scorer state to %s", model_path)
        return model_path

    # -- top level ----------------------------------------------------

    def run(self) -> pd.DataFrame:
        repos = self.load_targets()
        features = self.build_features(repos)
        scores = self.score(features)
        self.persist_model()
        self.write_submission(scores)
        return scores


def main() -> None:
    config = load_config()
    setup_logging(config["runtime"]["log_level"])
    pipeline = OriginalityPipeline(config)
    scores = pipeline.run()
    logger.info(
        "Done. Originality range [%.4f, %.4f], mean %.4f",
        scores["originality"].min(),
        scores["originality"].max(),
        scores["originality"].mean(),
    )


if __name__ == "__main__":
    main()
