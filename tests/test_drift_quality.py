"""Shape drift (robust skewness) and data-quality-aware retraining."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nvda import policy
from nvda.agent import training_quality
from nvda.drift import bowley_skew, data_drift_stats


def _frame(returns, start="2020-01-01", vol=1e7):
    close = 100 * np.exp(np.cumsum(returns))
    dates = pd.bdate_range(start, periods=len(returns)).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "open": close, "high": close * 1.01, "low": close * 0.99,
                         "close": close, "volume": np.full(len(returns), vol)})


def test_bowley_skew_is_robust_to_single_outlier():
    x = np.random.default_rng(0).normal(0, 0.02, 250)
    y = x.copy(); y[0] = 0.5           # one earnings-style jump
    assert abs(bowley_skew(x) - bowley_skew(y)) < 0.05


def test_shape_shift_alone_triggers_drift():
    rng = np.random.default_rng(1)
    ref = _frame(rng.normal(0, 0.02, 250))
    # same scale, strongly right-skewed body: most days slightly down, a quarter sharply up
    rec_r = np.array([-0.010] * 6 + [-0.009] * 6 + [0.030] * 8)
    rng.shuffle(rec_r)
    rec = _frame(rec_r, start="2021-01-01")
    stats, reasons = data_drift_stats(rec, ref)
    assert stats["skew_shift"]["triggered"], stats["skew_shift"]
    assert any("skewness" in r for r in reasons)


def test_clean_window_does_not_trigger_shape_drift():
    rng = np.random.default_rng(2)
    r = rng.normal(0, 0.02, 270)
    stats, _ = data_drift_stats(_frame(r[250:], start="2021-01-01"), _frame(r[:250]))
    assert not stats["skew_shift"]["triggered"]


def test_quality_gate_blocks_retrain_on_malformed_burst_and_recovers():
    hist = _frame(np.random.default_rng(3).normal(0, 0.02, 300))
    bad = [{"bad": True}] * 8 + [{"bad": False}] * 12          # 40% malformed
    q = training_quality(hist, bad)
    assert not q["ok"] and "recent invalid ratio" in q["reasons"][0]
    good = [{"bad": True}] * 2 + [{"bad": False}] * 18         # quality recovered
    assert training_quality(hist, good)["ok"]


def test_large_real_move_is_warning_not_blocker():
    r = np.random.default_rng(4).normal(0, 0.02, 300); r[-5] = 0.6   # instructor-style price shock
    q = training_quality(_frame(r), [{"bad": False}] * 20)
    assert q["ok"], "a genuine price shift must never block the retrain it requires"
    assert q["extreme_returns"] == 1 and q["warnings"]


def test_policy_thresholds_are_frozen_constants():
    assert policy.SKEW_SHIFT_MAX == 0.6 and policy.DQ_MAX_INVALID_RATIO == 0.25
