"""Model promotion / fallback / quality-gate tests (no dependency on step-2 modules)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from nvda import policy
from nvda.gate import quality_gate
from nvda.registry import ModelRegistry, PromotionError, file_sha256


class ConstModel:
    """Picklable stand-in estimator returning a constant P(UP)."""

    def __init__(self, p: float):
        self.p = p

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 1 - self.p), np.full(n, self.p)])


HOLD_DATES = list(pd.bdate_range("2020-01-01", periods=policy.GATE_HOLDOUT).strftime("%Y-%m-%d"))


def make_candidate(tmp_path, version: str, p: float = 0.55, brier: float = 0.24,
                   trained_through: str = "2020-01-10", window: bool = True):
    d = tmp_path / "staging" / version
    d.mkdir(parents=True)
    path = d / "model.joblib"
    joblib.dump({"model": ConstModel(p), "feature_columns": ["f1"], "params": {"p": p},
                 "trained_through": trained_through, "data_sha256": "ab" * 32}, path)
    sha = file_sha256(path)
    (d / "meta.json").write_text(json.dumps({"version": version, "model_sha256": sha,
                                             "trained_through": trained_through}))
    return SimpleNamespace(version=version, artifact_path=path, model_sha256=sha,
                           trained_through=trained_through, data_sha256="ab" * 32, data_version="v1",
                           metrics={},
                           holdout_metrics=({"brier": brier, "n": len(HOLD_DATES), "start": HOLD_DATES[0],
                                             "end": HOLD_DATES[-1]} if window else {"brier": brier}), mlflow_run_id=None, params={"p": p})


def history_df(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    dates = pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "open": close, "high": close * 1.01, "low": close * 0.99,
                         "close": close,
                         "volume": rng.integers(500_000, 2_000_000, n)})


def test_promotion_swaps_pointer_and_keeps_previous(tmp_path):
    reg = ModelRegistry(tmp_path / "models")
    c1 = make_candidate(tmp_path, "m1")
    c2 = make_candidate(tmp_path, "m2", p=0.6)
    s1 = reg.promote(c1)
    assert s1.kind == "champion" and s1.sha256 == c1.model_sha256
    s2 = reg.promote(c2)
    assert s2.version == "m2" and s2.sha256 == c2.model_sha256
    cur = reg.current()
    assert cur["champion"] == "m2" and cur["previous"] == "m1"
    assert [h["champion"] for h in reg.history()] == ["m1", "m2"]
    served = reg.load_serving()
    assert served.version == "m2" and served.kind == "champion"
    assert served.model.predict_proba([[0]])[0, 1] == pytest.approx(0.6)


def test_promotion_rejects_sha_mismatch_and_keeps_pointer(tmp_path):
    reg = ModelRegistry(tmp_path / "models")
    reg.promote(make_candidate(tmp_path, "m1"))
    bad = make_candidate(tmp_path, "m2")
    bad.model_sha256 = "0" * 64
    with pytest.raises(PromotionError):
        reg.promote(bad)
    assert reg.current()["champion"] == "m1"


def test_corrupted_champion_falls_back_to_previous(tmp_path):
    reg = ModelRegistry(tmp_path / "models")
    reg.promote(make_candidate(tmp_path, "m1"))
    reg.promote(make_candidate(tmp_path, "m2"))
    (tmp_path / "models" / "m2" / "model.joblib").write_bytes(b"corrupted")
    served = reg.load_serving()
    assert served.version == "m1" and served.kind == "previous"
    assert reg.last_load_errors and reg.last_load_errors[0]["version"] == "m2"


def test_no_models_uses_baseline_fallback_with_real_sha(tmp_path):
    reg = ModelRegistry(tmp_path / "models")
    served = reg.load_serving(history_df())
    assert served.kind == "baseline-fallback"
    art = tmp_path / "models" / "baseline-fallback" / "model.joblib"
    assert served.sha256 == file_sha256(art) and len(served.sha256) == 64
    assert served.version.startswith("baseline-fallback-")
    p = float(np.asarray(served.model.predict_proba(pd.DataFrame({"x": [0.0]})))[0, 1]) \
        if served.feature_columns is None else 0.5
    assert 0.0 <= p <= 1.0


def test_rollback(tmp_path):
    reg = ModelRegistry(tmp_path / "models")
    reg.promote(make_candidate(tmp_path, "m1"))
    reg.promote(make_candidate(tmp_path, "m2"))
    served = reg.rollback()
    assert served.version == "m1"
    assert reg.current()["champion"] == "m1" and reg.current()["previous"] == "m2"
    assert reg.history()[-1]["action"] == "rollback"


def _holdout(n: int = policy.GATE_HOLDOUT, total: int = 200):
    rng = np.random.default_rng(1)
    y_all = (rng.random(total) < 0.55).astype(float)
    X = pd.DataFrame({"f1": np.zeros(n)})
    return X, y_all[-n:], list(HOLD_DATES[:n]), y_all


def _brier_const(p, y):
    return float(np.mean((p - y) ** 2))


def test_gate_pass_vs_incumbent_and_baseline(tmp_path):
    reg = ModelRegistry(tmp_path / "models")
    incumbent = reg.promote(make_candidate(tmp_path, "m1", p=0.3))  # bad incumbent
    hold = _holdout()
    good = _brier_const(0.55, hold[1])
    cand = make_candidate(tmp_path, "m2", brier=good)
    res = quality_gate(cand, incumbent, history_df(), holdout=hold)
    assert res.passed, res.reasons
    assert res.criteria["brier_vs_incumbent"]["applied"] is True
    assert res.incumbent["brier"] > good
    assert res.criteria["brier_vs_baseline"]["threshold"] == pytest.approx(
        res.baseline["brier"] + policy.GATE_MAX_DELTA_VS_BASELINE)


def test_gate_rejects_worse_than_incumbent_and_incumbent_kept(tmp_path):
    reg = ModelRegistry(tmp_path / "models")
    incumbent = reg.promote(make_candidate(tmp_path, "m1", p=0.55))
    hold = _holdout()
    inc_brier = _brier_const(0.55, hold[1])
    cand = make_candidate(tmp_path, "m2", brier=inc_brier + policy.GATE_MAX_DELTA_VS_INCUMBENT + 0.02)
    res = quality_gate(cand, incumbent, history_df(), holdout=hold)
    assert not res.passed
    assert res.criteria["brier_vs_incumbent"]["passed"] is False
    assert res.incumbent["brier"] == pytest.approx(inc_brier)
    # caller does not promote on failure -> incumbent still serving
    assert reg.load_serving().version == "m1"


def test_gate_rejects_nonfinite_and_future_cutoff(tmp_path):
    hold = _holdout()
    cand = make_candidate(tmp_path, "m3", brier=float("nan"), trained_through="2099-01-01")
    res = quality_gate(cand, None, history_df(), holdout=hold)
    assert not res.passed
    assert res.criteria["probabilities_finite_in_range"]["passed"] is False
    assert res.criteria["trained_through_le_history"]["passed"] is False
    assert res.criteria["brier_vs_incumbent"]["applied"] is False


def test_gate_baseline_fallback_incumbent_compares_baseline_only(tmp_path):
    reg = ModelRegistry(tmp_path / "models")
    inc = reg.load_serving(history_df())
    hold = _holdout()
    cand = make_candidate(tmp_path, "m4", brier=0.2)
    res = quality_gate(cand, inc, history_df(), holdout=hold)
    assert res.passed and res.criteria["brier_vs_incumbent"]["applied"] is False


class BrokenModel:
    def predict_proba(self, X):
        raise RuntimeError("feature schema changed")


def test_gate_fails_closed_when_incumbent_unscorable(tmp_path):
    from nvda.registry import ServingModel

    inc = ServingModel(version="m0", model=BrokenModel(), sha256="0" * 64, trained_through="2020-01-01",
                       kind="champion", feature_columns=["f1"])
    res = quality_gate(make_candidate(tmp_path, "m5", brier=0.1), inc, history_df(), holdout=_holdout())
    assert not res.passed
    assert any(r.startswith("incumbent_unscorable") for r in res.reasons)


def test_gate_rejects_holdout_mismatch(tmp_path):
    cand = make_candidate(tmp_path, "m6", brier=0.1)
    cand.holdout_metrics["start"] = "1999-01-01"
    res = quality_gate(cand, None, history_df(), holdout=_holdout())
    assert not res.passed and res.criteria["holdout_matches_gate"]["passed"] is False
    assert any(r.startswith("holdout_mismatch") for r in res.reasons)


def test_gate_scores_artifact_when_no_window_recorded(tmp_path):
    hold = _holdout()
    cand = make_candidate(tmp_path, "m7", p=0.55, brier=0.0, window=False)  # claimed brier ignored
    res = quality_gate(cand, None, history_df(), holdout=hold)
    assert res.candidate["holdout_metrics"]["brier"] == pytest.approx(_brier_const(0.55, hold[1]))
    assert "artifact" in res.criteria["candidate_brier_source"]["value"]


def test_build_holdout_validates_history():
    from nvda.gate import build_holdout

    h = history_df(200)
    bad = h.copy()
    bad.loc[150, "close"] = -1.0  # invalid bar must be dropped, not used
    X, y, dates, _ = build_holdout(bad)
    assert h.loc[150, "date"] not in dates
    assert len(y) == len(dates) <= policy.GATE_HOLDOUT


def test_promotion_history_record(tmp_path):
    reg = ModelRegistry(tmp_path / "models")
    c = make_candidate(tmp_path, "m1")
    c.mlflow_run_id = None
    s = reg.promote(c)
    h = reg.history()[-1]
    for k in ("promoted_at", "version", "sha256", "mlflow_run_id"):
        assert k in h
    assert h["sha256"] == c.model_sha256 and h["mlflow"]["status"] == "skipped"
    assert s.meta["mlflow_promotion"]["status"] == "skipped"
