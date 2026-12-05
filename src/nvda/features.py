"""Past-only, scale-free features and next-session labels.

Input frames are expected to contain only *valid* bars (see ``nvda.validation``).
Rows dropped as invalid simply disappear: every feature is computed over
consecutive valid rows, so a dropped row never introduces NaN/inf into
neighbours. All features are ratios / log-ratios / z-scores, so they are
invariant to price level and split-adjustment basis (scale-free).

Row t of ``build_features`` uses only rows <= t (rolling windows and
``shift(k>=1)`` look backwards only).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RETURN_LAGS = (1, 2, 5, 10, 20)
VOL_WINDOWS = (5, 10, 20)

FEATURE_COLUMNS: list[str] = (
    [f"ret_{k}" for k in RETURN_LAGS]
    + [f"vol_{w}" for w in VOL_WINDOWS]
    + [
        "vol_ratio_5_20",
        "logvol_z20",
        "hl_range",
        "co_body",
        "close_ma10",
        "close_ma20",
        "gap",
    ]
)


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = out["date"].astype(str)
    out = out.sort_values("date", kind="stable").drop_duplicates("date", keep="last")
    return out.set_index("date")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix indexed by date (rows with incomplete history contain NaN)."""
    d = _prep(df)
    close = d["close"].astype(float)
    logc = np.log(close)
    r1 = logc.diff()
    f = pd.DataFrame(index=d.index)
    for k in RETURN_LAGS:
        f[f"ret_{k}"] = logc - logc.shift(k)
    for w in VOL_WINDOWS:
        f[f"vol_{w}"] = r1.rolling(w, min_periods=w).std()
    f["vol_ratio_5_20"] = f["vol_5"] / f["vol_20"].replace(0.0, np.nan)
    lv = np.log1p(d["volume"].astype(float))
    lv_mean = lv.rolling(20, min_periods=20).mean()
    lv_std = lv.rolling(20, min_periods=20).std()
    f["logvol_z20"] = (lv - lv_mean) / lv_std.replace(0.0, np.nan)
    f["hl_range"] = (d["high"] - d["low"]) / close
    f["co_body"] = (close - d["open"]) / close
    f["close_ma10"] = close / close.rolling(10, min_periods=10).mean() - 1.0
    f["close_ma20"] = close / close.rolling(20, min_periods=20).mean() - 1.0
    f["gap"] = np.log(d["open"].astype(float)) - logc.shift(1)
    f = f.replace([np.inf, -np.inf], np.nan)
    return f[FEATURE_COLUMNS]


def build_labels(df: pd.DataFrame) -> pd.Series:
    """label[t] = 1 if close[t+1] > close[t] else 0 (ties DOWN); last row NaN."""
    d = _prep(df)
    close = d["close"].astype(float)
    nxt = close.shift(-1)
    y = (nxt > close).astype(float)
    y[nxt.isna()] = np.nan
    y.name = "label"
    return y


def label_dates(df: pd.DataFrame) -> pd.Series:
    """For each row t, the date whose close resolves label[t] (next valid row)."""
    d = _prep(df)
    s = pd.Series(d.index, index=d.index).shift(-1)
    s.name = "label_date"
    return s


def training_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], str | None]:
    """Rows with a known label and complete features.

    Returns ``(X, y, dates, trained_through)`` where ``trained_through`` is the
    date of the next-session close that resolved the last labeled row (the
    latest observation used in fitting, including labels). Never exceeds the
    last date of ``df``.
    """
    X = build_features(df)
    y = build_labels(df)
    ld = label_dates(df)
    mask = y.notna() & X.notna().all(axis=1)
    X = X[mask]
    y = y[mask].astype(int)
    dates = list(X.index)
    trained_through = str(ld[mask].iloc[-1]) if len(dates) else None
    return X, y, dates, trained_through


def latest_features(df: pd.DataFrame) -> pd.DataFrame | None:
    """Single-row feature frame for the last bar, or None if incomplete."""
    X = build_features(df)
    if X.empty:
        return None
    row = X.iloc[[-1]]
    if row.isna().any(axis=1).iloc[0]:
        return None
    return row
