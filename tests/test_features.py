import numpy as np
import pandas as pd

from nvda.features import FEATURE_COLUMNS, build_features, build_labels, training_frame


def synth(n=120, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = close * (1 + rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    dates = pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.integers(1_000_000, 5_000_000, n)})


def test_features_past_only():
    df = synth()
    t = 80
    base = build_features(df)
    pert = df.copy()
    pert.loc[t + 1:, ["open", "high", "low", "close"]] *= 3.0
    pert.loc[t + 1:, "volume"] *= 7
    after = build_features(pert)
    pd.testing.assert_frame_equal(base.iloc[: t + 1], after.iloc[: t + 1])


def test_features_scale_free():
    df = synth()
    scaled = df.copy()
    scaled[["open", "high", "low", "close"]] *= 0.25  # e.g. a 4:1 split adjustment
    a, b = build_features(df).dropna(), build_features(scaled).dropna()
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-12)
    assert list(a.columns) == FEATURE_COLUMNS


def test_labels_next_day_and_ties_down():
    df = pd.DataFrame({"date": ["2025-03-06", "2025-03-07", "2025-03-10", "2025-03-11"],
                       "open": [1, 1, 1, 1], "high": [200] * 4, "low": [0.5] * 4,
                       "close": [123.0, 125.0, 125.0, 121.0], "volume": [1, 1, 1, 1]})
    y = build_labels(df)
    assert y.iloc[0] == 1  # 125 > 123
    assert y.iloc[1] == 0  # tie -> DOWN
    assert y.iloc[2] == 0
    assert np.isnan(y.iloc[-1])  # last row unlabeled
    # labels depend only on t+1: changing close at t+2 leaves label[t] unchanged
    df2 = df.copy()
    df2.loc[3, "close"] = 999.0
    assert build_labels(df2).iloc[0] == y.iloc[0]


def test_training_frame_trained_through():
    df = synth()
    X, y, dates, through = training_frame(df)
    assert X.notna().all().all() and len(X) == len(y) == len(dates)
    assert dates[-1] == df["date"].iloc[-2]  # last row has no label
    assert through == df["date"].iloc[-1]  # next-day close of last labeled row
    assert through <= df["date"].max()


def test_dropped_rows_use_consecutive_valid_rows():
    df = synth().drop(index=[50, 51]).reset_index(drop=True)
    f = build_features(df)
    assert f.iloc[30:].notna().all().all()
    assert np.isfinite(f.iloc[30:].to_numpy()).all()
