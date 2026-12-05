"""Validation of received bars against the README bars contract.

Design (see DECISIONS.md):
- Per-row problems drop only that row; the snapshot as a whole is still usable.
- Duplicate dates: identical copies -> keep one (non-fatal); conflicting copies
  -> every copy for that date is dropped (we cannot know which is right).
- Out-of-order input is recorded (``not_ascending``) and the valid rows are sorted.
- Volume must be a non-negative integer. JSON has a single number type, so an
  integral float such as ``1e8`` / ``100.0`` is accepted and coerced to int;
  ``1.5``, negatives, bools, strings, NaN/inf are rejected.
- ``latest_valid`` is True only when the ``as_of`` bar was received and passed.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date as _date
from typing import Any

import pandas as pd

from nvda.data import COLUMNS, PRICE_COLUMNS, bars_to_frame

# Far above any real session volume and well inside int64 (no OverflowError).
MAX_VOLUME = 10**13

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class Issue:
    date: str | None
    rule: str
    detail: str


@dataclass
class ValidationResult:
    valid: pd.DataFrame
    issues: list[Issue] = field(default_factory=list)
    latest_valid: bool = False
    n_received: int = 0
    n_valid: int = 0

    @property
    def rules(self) -> set[str]:
        return {i.rule for i in self.issues}


def is_iso_date(value: Any) -> bool:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        return False
    try:
        _date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_row(bar: dict) -> tuple[dict | None, list[tuple[str, str]]]:
    """Return (normalized bar or None, [(rule, detail), ...])."""
    errs: list[tuple[str, str]] = []
    missing = [k for k in COLUMNS if k not in bar]
    if missing:
        return None, [("missing_key", f"missing {missing}")]
    if not is_iso_date(bar["date"]):
        errs.append(("bad_date", f"date {bar['date']!r} is not a valid YYYY-MM-DD"))
    for k in PRICE_COLUMNS:
        v = bar[k]
        if not _is_number(v):
            errs.append(("non_numeric", f"{k}={v!r} is not a finite number"))
        elif v <= 0:
            errs.append(("non_positive_price", f"{k}={v!r} must be > 0"))
    vol = bar["volume"]
    if not _is_number(vol):
        errs.append(("bad_volume", f"volume={vol!r} is not a finite number"))
    elif isinstance(vol, float) and not vol.is_integer():
        errs.append(("bad_volume", f"volume={vol!r} is fractional"))
    elif vol < 0:
        errs.append(("bad_volume", f"volume={vol!r} is negative"))
    elif vol > MAX_VOLUME:
        errs.append(("bad_volume", f"volume={vol!r} exceeds sanity cap {MAX_VOLUME}"))
    if errs:
        return None, errs
    o, h, lo, c = (float(bar[k]) for k in PRICE_COLUMNS)
    if lo > h:
        errs.append(("ohlc_inconsistent", f"low {lo} > high {h}"))
    if not (lo <= o <= h):
        errs.append(("ohlc_inconsistent", f"open {o} outside [low {lo}, high {h}]"))
    if not (lo <= c <= h):
        errs.append(("ohlc_inconsistent", f"close {c} outside [low {lo}, high {h}]"))
    if errs:
        return None, errs
    return {"date": bar["date"], "open": o, "high": h, "low": lo, "close": c, "volume": int(vol)}, []


def _same(a: dict, b: dict) -> bool:
    # Identical means the same contract fields with the same JSON values
    # (type-aware so that True != 1 and "1" != 1).
    for k in COLUMNS:
        x, y = a.get(k, ...), b.get(k, ...)
        if type(x) is not type(y) and not (_is_number(x) and _is_number(y)):
            return False
        if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
            continue
        if x != y:
            return False
    return True


def validate_bars(bars: list[dict], as_of: str | None) -> ValidationResult:
    issues: list[Issue] = []
    if not isinstance(bars, list):
        issues.append(Issue(None, "bad_payload", f"bars is {type(bars).__name__}, expected list"))
        return ValidationResult(bars_to_frame([]), issues, False, 0, 0)

    n_received = len(bars)
    if as_of is not None and not is_iso_date(as_of):
        issues.append(Issue(None, "bad_as_of", f"as_of {as_of!r} is not a valid date"))

    # 1. Structural screen + order check on the received sequence.
    dated: list[tuple[str, dict]] = []
    prev: str | None = None
    order_bad = False
    for i, bar in enumerate(bars):
        if not isinstance(bar, dict):
            issues.append(Issue(None, "not_object", f"bars[{i}] is {type(bar).__name__}"))
            continue
        d = bar.get("date")
        if not is_iso_date(d):
            issues.append(Issue(d if isinstance(d, str) else None, "bad_date", f"bars[{i}].date={d!r}"))
            continue
        if prev is not None and d < prev:
            order_bad = True  # equal dates are handled as duplicates below
        prev = d if prev is None or d > prev else prev
        dated.append((d, bar))
    if order_bad:
        issues.append(Issue(None, "not_ascending", "bars are not in ascending date order; valid rows were sorted"))

    # 2. Duplicates.
    groups: dict[str, list[dict]] = {}
    for d, bar in dated:
        groups.setdefault(d, []).append(bar)
    unique: list[dict] = []
    for d, rows in groups.items():
        if len(rows) == 1:
            unique.append(rows[0])
        elif all(_same(rows[0], r) for r in rows[1:]):
            issues.append(Issue(d, "duplicate_identical", f"{len(rows)} identical copies; kept one"))
            unique.append(rows[0])
        else:
            issues.append(Issue(d, "duplicate_conflict", f"{len(rows)} conflicting copies; all dropped"))

    # 3. Per-row rules.
    valid_rows: list[dict] = []
    for bar in unique:
        norm, errs = _check_row(bar)
        for rule, detail in errs:
            issues.append(Issue(bar.get("date"), rule, detail))
        if norm is None:
            continue
        if as_of is not None and is_iso_date(as_of) and norm["date"] > as_of:
            issues.append(Issue(norm["date"], "future_date", f"date after as_of {as_of}"))
            continue
        valid_rows.append(norm)

    valid = bars_to_frame(valid_rows)
    valid_dates = set(valid["date"])

    # 4. Latest bar / as_of.
    if as_of is not None:
        last_received = max(groups) if groups else None
        if last_received != as_of:
            issues.append(Issue(as_of, "as_of_mismatch", f"last received date {last_received} != as_of {as_of}"))
        latest_valid = as_of in valid_dates
        if as_of in groups and not latest_valid:
            issues.append(Issue(as_of, "latest_invalid", "the as_of bar failed validation"))
    else:
        last_received = max(groups) if groups else None
        latest_valid = last_received is not None and last_received in valid_dates

    return ValidationResult(valid, issues, latest_valid, n_received, len(valid))
