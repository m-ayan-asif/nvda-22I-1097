"""Dataset loading, bar/frame conversion and canonical snapshot hashing."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from nvda.policy import SYMBOL

COLUMNS = ["date", "open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a development CSV (raw multi-ticker with ``Name`` or NVDA-only).

    Returns columns exactly ``date,open,high,low,close,volume`` with ``date`` as
    an ISO ``YYYY-MM-DD`` string, stably sorted by date. Invalid rows are NOT
    dropped here; ``nvda.validation`` decides.
    """
    df = pd.read_csv(path, dtype={"date": str}, keep_default_na=True)
    df.columns = [str(c).strip() for c in df.columns]
    name_col = next((c for c in df.columns if c.lower() == "name"), None)
    if name_col is not None:
        df = df[df[name_col].astype(str).str.strip().str.upper() == SYMBOL]
    df = df.rename(columns={c: c.lower() for c in df.columns})
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"dataset {path} missing columns: {missing}")
    df = df[COLUMNS].copy()
    df["date"] = df["date"].astype(str).str.strip()
    for col in PRICE_COLUMNS + ["volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    return df


def _py(value: Any, *, integral: bool = False) -> Any:
    """Convert numpy/pandas scalars to plain Python for JSON."""
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and integral and math.isfinite(value) and value.is_integer():
        return int(value)
    return value


def frame_to_bars(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> list of bar dicts with plain Python values (volume int)."""
    bars = []
    for row in df[COLUMNS].itertuples(index=False):
        bars.append(
            {
                "date": str(row.date),
                "open": _py(row.open),
                "high": _py(row.high),
                "low": _py(row.low),
                "close": _py(row.close),
                "volume": _py(row.volume, integral=True),
            }
        )
    return bars


def bars_to_frame(bars: list[dict]) -> pd.DataFrame:
    """List of (already validated) bar dicts -> DataFrame sorted by date."""
    if not bars:
        df = pd.DataFrame({c: pd.Series(dtype="object" if c == "date" else "float64") for c in COLUMNS})
        df["volume"] = df["volume"].astype("int64")
        return df
    df = pd.DataFrame([{c: b[c] for c in COLUMNS} for b in bars], columns=COLUMNS)
    df["date"] = df["date"].astype(str)
    for col in PRICE_COLUMNS:
        df[col] = df[col].astype("float64")
    df["volume"] = df["volume"].astype("int64")
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def _sort_key(bar: Any) -> tuple[int, str]:
    # Stable sort by date. Bars without a string date (adversarial input) keep
    # their relative order after all dated bars instead of crashing the sort.
    if isinstance(bar, dict) and isinstance(bar.get("date"), str):
        return (0, bar["date"])
    return (1, "")


def canonical_json(bars: list[Any]) -> str:
    """README reference serialization. Raises on NaN/inf or unserializable data."""
    ordered = sorted(bars, key=_sort_key)
    return json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_sha256(bars: list[Any]) -> str | None:
    """Lowercase SHA-256 hex of canonical_json(bars) in UTF-8; None if it cannot serialize."""
    try:
        text = canonical_json(bars)
    except (TypeError, ValueError, RecursionError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
