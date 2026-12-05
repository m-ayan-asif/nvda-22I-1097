"""Estimators: the instructor-rule baseline and the chosen model family.

``DEFAULT_PARAMS`` records the configuration selected by ``python -m nvda.evaluate``
(walk-forward, see evidence/model_selection.json and DECISIONS.md "Model selection").
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from nvda import policy

# Chosen by nvda.evaluate (walk-forward mean Brier; see DECISIONS.md).
DEFAULT_PARAMS: dict = {"kind": "logreg", "C": 0.001}


# Standardised features are clipped to +-Z_CLIP so out-of-range inputs (e.g. a volatility shock)
# cannot drive the linear model to extreme probabilities by extrapolation.
Z_CLIP = 3.0


class ClipTransformer(BaseEstimator, TransformerMixin):
    """Clip (already standardised) features to [-limit, limit]. Picklable, stateless."""

    def __init__(self, limit: float = Z_CLIP):
        self.limit = limit

    def fit(self, X, y=None):  # noqa: ARG002
        return self

    def __sklearn_is_fitted__(self) -> bool:  # stateless
        return True

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), -self.limit, self.limit)


class BaselineModel:
    """Historical UP fraction over the last ``policy.BASELINE_WINDOW`` labels,
    clipped to ``policy.BASELINE_CLIP`` (the instructor's disclosed baseline)."""

    def __init__(self, window: int = policy.BASELINE_WINDOW, clip: tuple[float, float] = policy.BASELINE_CLIP):
        self.window = window
        self.clip = clip
        self.p_up_: float | None = None
        self.classes_ = np.array([0, 1])

    def fit(self, X, y) -> "BaselineModel":  # noqa: ARG002 - X unused by design
        yy = np.asarray(y, dtype=float)
        yy = yy[~np.isnan(yy)][-self.window:]
        p = float(yy.mean()) if len(yy) else 0.5
        self.p_up_ = float(min(max(p, self.clip[0]), self.clip[1]))
        return self

    def predict_proba(self, X) -> np.ndarray:
        if self.p_up_ is None:
            raise RuntimeError("BaselineModel not fitted")
        n = len(X)
        return np.column_stack([np.full(n, 1.0 - self.p_up_), np.full(n, self.p_up_)])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)

    def get_params(self, deep: bool = True) -> dict:  # noqa: ARG002
        return {"window": self.window, "clip": self.clip}


def make_model(params: dict | None = None):
    """Build an unfitted estimator. Default = ``DEFAULT_PARAMS`` (StandardScaler + LogisticRegression)."""
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    kind = p.get("kind", "logreg")
    if kind == "baseline":
        return BaselineModel()
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_depth=p.get("max_depth", 2),
            max_iter=p.get("max_iter", 100),
            learning_rate=p.get("learning_rate", 0.03),
            min_samples_leaf=p.get("min_samples_leaf", 50),
            l2_regularization=p.get("l2_regularization", 1.0),
            random_state=policy.RANDOM_SEED,
        )
    if kind != "logreg":
        raise ValueError(f"unknown model kind {kind!r}")
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clip", ClipTransformer(float(p.get("z_clip", Z_CLIP)))),
            ("clf", LogisticRegression(C=float(p.get("C", 0.001)), max_iter=1000, random_state=policy.RANDOM_SEED)),
        ]
    )


def predict_proba_up(model, X_row: pd.DataFrame) -> float:
    """P(UP) for a single feature row, finite and clipped to ``policy.PROB_CLIP``."""
    p = float(model.predict_proba(X_row)[:, 1][-1])
    if not math.isfinite(p):
        raise ValueError("model produced a non-finite probability")
    return float(min(max(p, policy.PROB_CLIP[0]), policy.PROB_CLIP[1]))
