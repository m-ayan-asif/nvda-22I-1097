import json
import pickle

import joblib
import numpy as np
import pytest

from nvda import policy
from nvda.features import training_frame
from nvda.model import BaselineModel, make_model, predict_proba_up
from nvda.train import InsufficientDataError, train_candidate
from tests.test_features import synth


def test_baseline_instructor_rule():
    y = [1] * 50 + [0] * 70  # last 60 labels: 0 ones -> 0.0 -> clipped to 0.05
    assert BaselineModel().fit(None, y).p_up_ == pytest.approx(0.05)
    y = [0] * 10 + [1] * 45 + [0] * 15  # last 60: 45 UP -> 0.75
    assert BaselineModel().fit(None, y).p_up_ == pytest.approx(0.75)
    y = [1, 1, 0]  # fewer than 60 labels: use what exists
    m = BaselineModel().fit(None, y)
    assert m.p_up_ == pytest.approx(2 / 3)
    assert pickle.loads(pickle.dumps(m)).predict_proba([[0]])[0, 1] == pytest.approx(2 / 3)
    assert BaselineModel().fit(None, [1] * 60).p_up_ == pytest.approx(policy.BASELINE_CLIP[1])


def test_probability_finite_and_clipped():
    X, y, _, _ = training_frame(synth(300))
    m = make_model().fit(X, y)
    for i in range(-5, 0):
        p = predict_proba_up(m, X.iloc[[i]])
        assert np.isfinite(p) and policy.PROB_CLIP[0] <= p <= policy.PROB_CLIP[1]


def test_insufficient_data(tmp_path):
    with pytest.raises(InsufficientDataError):
        train_candidate(synth(100), tmp_path, "test", None)


def test_training_deterministic_and_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    df = synth(400, seed=3)
    a = train_candidate(df, tmp_path / "a", "test", "synthetic")
    b = train_candidate(df, tmp_path / "b", "test", "synthetic")
    assert a.model_sha256 == b.model_sha256 and a.version == b.version
    assert a.trained_through == df["date"].iloc[-1]
    art_a, art_b = joblib.load(a.artifact_path), joblib.load(b.artifact_path)
    X, _, _, _ = training_frame(df)
    np.testing.assert_array_equal(art_a["model"].predict_proba(X), art_b["model"].predict_proba(X))
    assert art_a["trained_through"] == a.trained_through
    for k in ("brier", "baseline_brier", "accuracy", "balanced_accuracy", "log_loss", "n"):
        assert k in a.holdout_metrics
    assert a.holdout_metrics["n"] == policy.GATE_HOLDOUT
    meta = json.loads((tmp_path / "a" / a.version / "meta.json").read_text())
    assert meta["model_sha256"] == a.model_sha256


def test_extreme_features_are_clipped():
    """A x10 feature shock (far outside the training range) must not produce extreme probabilities."""
    X, y, _, _ = training_frame(synth(400, seed=5))
    extreme = X.iloc[[-1]] * 10.0
    default = make_model().fit(X, y)
    p_default = predict_proba_up(default, extreme)
    assert 0.3 <= p_default <= 0.7
    # the scaled+clipped representation is bounded to +-Z_CLIP
    z = default[:-1].transform(extreme)
    assert np.abs(z).max() <= 3.0 + 1e-12
    # a weakly-regularised LR: clipping keeps it far closer to the base rate than raw extrapolation
    base = float(y.mean())
    clipped = make_model({"C": 1.0}).fit(X, y)
    unclipped = make_model({"C": 1.0, "z_clip": float("inf")}).fit(X, y)
    d_clip = abs(clipped.predict_proba(extreme)[0, 1] - base)
    d_raw = abs(unclipped.predict_proba(extreme)[0, 1] - base)
    assert d_clip < d_raw
    assert pickle.loads(pickle.dumps(default)).predict_proba(extreme)[0, 1] == pytest.approx(
        default.predict_proba(extreme)[0, 1])
