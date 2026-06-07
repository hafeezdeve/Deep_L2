"""Optional XGBoost calibration head.

Used only when config.model.prior_blend_weight > 0. It fits a gradient-boosted
regressor on the engineered features against the sample originality labels, then
the pipeline blends its output with the unsupervised composite:

    final = (1 - b) * composite + b * xgb_prediction

This exists for users who want to lean on the provided labels. It is OFF by
default because those labels look synthetic. The module is fully functional and
cross-validated so the blend path is real, not a stub.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

try:
    from xgboost import XGBRegressor
    _XGB_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without xgboost installed
    _XGB_AVAILABLE = False

from ..model.scorer import COMPOSITE_FEATURES
from ..utils.common import setup_logging

logger = setup_logging()


class XGBCalibrator:
    """Gradient-boosted calibration against sample labels."""

    def __init__(self, config: dict[str, Any]) -> None:
        if not _XGB_AVAILABLE:
            raise ImportError(
                "xgboost is required for the calibration head. "
                "Install it or keep model.prior_blend_weight at 0."
            )
        m = config["model"]
        self.params = {
            "n_estimators": m["n_estimators"],
            "max_depth": m["max_depth"],
            "learning_rate": m["learning_rate"],
            "subsample": m["subsample"],
            "colsample_bytree": m["colsample_bytree"],
            "random_state": m["random_state"],
            "objective": "reg:squarederror",
            "n_jobs": config["runtime"]["parallel_workers"],
        }
        self.cv_folds: int = m["cv_folds"]
        self.model: XGBRegressor | None = None

    @staticmethod
    def _matrix(features: pd.DataFrame) -> np.ndarray:
        return features[list(COMPOSITE_FEATURES)].astype(float).to_numpy()

    def cross_validate(self, features: pd.DataFrame, labels: np.ndarray) -> float:
        """Return mean RMSE across folds; documents how trustworthy the fit is."""
        X = self._matrix(features)
        y = labels.astype(float)
        kf = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.params["random_state"])
        rmses: list[float] = []
        for train_idx, val_idx in kf.split(X):
            model = XGBRegressor(**self.params)
            model.fit(X[train_idx], y[train_idx])
            preds = model.predict(X[val_idx])
            rmses.append(float(np.sqrt(mean_squared_error(y[val_idx], preds))))
        mean_rmse = float(np.mean(rmses))
        logger.info("XGB calibration CV RMSE: %.4f (+/- %.4f)", mean_rmse, float(np.std(rmses)))
        return mean_rmse

    def fit(self, features: pd.DataFrame, labels: np.ndarray) -> "XGBCalibrator":
        self.model = XGBRegressor(**self.params)
        self.model.fit(self._matrix(features), labels.astype(float))
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Calibrator must be fit before prediction.")
        preds = self.model.predict(self._matrix(features))
        return np.clip(preds, 0.0, 1.0)
