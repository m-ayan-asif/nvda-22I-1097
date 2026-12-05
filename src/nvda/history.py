"""Merge an authoritative bars snapshot into the persisted history."""
from __future__ import annotations

import pandas as pd

from nvda.data import COLUMNS


def merge_history(base: pd.DataFrame, snapshot_valid: pd.DataFrame, snapshot_dates: set[str]) -> pd.DataFrame:
    """Return base updated by a snapshot.

    The snapshot is authoritative for every date it covers (``snapshot_dates``,
    i.e. every date string received, valid or not): corrected bars replace the
    base row and a covered date that is now invalid is removed. Base rows for
    dates outside the snapshot are retained. Output: sorted, unique dates.
    """
    covered = {str(d) for d in snapshot_dates} | set(snapshot_valid["date"].astype(str))
    keep = base[~base["date"].astype(str).isin(covered)][COLUMNS]
    parts = [p for p in (keep, snapshot_valid[COLUMNS]) if len(p)]
    if not parts:
        return base[COLUMNS].iloc[0:0].reset_index(drop=True)
    merged = pd.concat(parts, ignore_index=True)
    merged["date"] = merged["date"].astype(str)
    merged = merged.drop_duplicates(subset="date", keep="last")
    return merged.sort_values("date", kind="stable").reset_index(drop=True)
