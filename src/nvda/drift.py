"""Data drift and performance-bias detection (thresholds frozen in ``nvda.policy``).

Data drift compares the most recent ``DRIFT_RECENT_WINDOW`` valid bars with a
reference window of up to ``DRIFT_REFERENCE_WINDOW`` valid bars that ends at the
serving model's ``trained_through`` (and strictly before the recent window, so
the two samples never overlap):

* volatility ratio  = std(log returns, recent) / std(log returns, reference);
  drift if > VOL_RATIO_HIGH or < VOL_RATIO_LOW;
* log-volume shift  = |mean(log1p volume, last VOLUME_RECENT_WINDOW bars) - mean(reference)| / std(reference),
  i.e. the shift measured in reference standard deviations; drift if > VOLUME_SHIFT_Z.
  (A standard-error z, std/sqrt(n), fires on most clean days because daily volume
  is strongly autocorrelated; see DECISIONS.md "Drift detection" for the calibration.)
* two-sample KS test on log returns; drift if p < KS_PVALUE.

Performance (bias) drift uses matured predictions only: rolling Brier of the last
DRIFT_RECENT_WINDOW settled PREDICTED records vs the instructor-rule baseline
(UP rate of the previous BASELINE_WINDOW valid labels, clipped) on the *same*
events; drift if model Brier > baseline Brier + PERF_BRIER_MARGIN. Needs
PERF_MIN_SETTLED settled records.

Below a minimum sample size a statistic is reported as ``insufficient`` and can
never trigger. ``detected`` = any statistic triggered. ``actionable`` = detected
and edge-triggered: no alert currently active (``last_alert_event_index`` None)
or at least DRIFT_COOLDOWN_EVENTS events since the last actionable alert.
Malformed rows never reach this module: it only sees validated history.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from nvda import policy

MIN_REFERENCE = 60  # reference bars required before data drift is evaluated


@dataclass
class DriftResult:
    detected: bool
    actionable: bool
    statistics: dict
    thresholds: dict
    window: dict
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def thresholds() -> dict:
    return {
        "vol_ratio_high": policy.VOL_RATIO_HIGH,
        "vol_ratio_low": policy.VOL_RATIO_LOW,
        "volume_shift_ref_std": policy.VOLUME_SHIFT_Z,
        "volume_recent_window": policy.VOLUME_RECENT_WINDOW,
        "ks_pvalue": policy.KS_PVALUE,
        "perf_brier_margin": policy.PERF_BRIER_MARGIN,
        "perf_min_settled": policy.PERF_MIN_SETTLED,
        "recent_window": policy.DRIFT_RECENT_WINDOW,
        "reference_window": policy.DRIFT_REFERENCE_WINDOW,
        "min_recent": policy.DRIFT_MIN_RECENT,
        "min_reference": MIN_REFERENCE,
        "cooldown_events": policy.DRIFT_COOLDOWN_EVENTS,
    }


def _f(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _log_returns(df: pd.DataFrame) -> np.ndarray:
    c = df["close"].astype(float).to_numpy()
    if len(c) < 2:
        return np.array([])
    return np.diff(np.log(c))


def data_drift_stats(recent: pd.DataFrame, ref: pd.DataFrame) -> tuple[dict, list[str]]:
    """Returns (statistics, reasons). Each statistic: value + triggered/insufficient."""
    from scipy.stats import ks_2samp

    stats: dict = {}
    reasons: list[str] = []
    # returns of the recent window include the transition into its first bar
    r_ref = _log_returns(ref)
    r_rec = _log_returns(pd.concat([ref.tail(1), recent]) if len(ref) else recent)
    if len(recent) < policy.DRIFT_MIN_RECENT or len(ref) < MIN_REFERENCE or len(r_rec) < 2:
        for name in ("vol_ratio", "volume_shift", "ks_returns", "skew_shift"):
            stats[name] = {"value": None, "triggered": False, "insufficient": True}
        return stats, reasons

    sd_ref = float(np.std(r_ref, ddof=1))
    sd_rec = float(np.std(r_rec, ddof=1))
    ratio = _f(sd_rec / sd_ref) if sd_ref > 0 else None
    trig = ratio is not None and (ratio > policy.VOL_RATIO_HIGH or ratio < policy.VOL_RATIO_LOW)
    stats["vol_ratio"] = {"value": ratio, "std_recent": sd_rec, "std_reference": sd_ref,
                          "triggered": bool(trig), "insufficient": False}
    if trig:
        reasons.append(f"vol_ratio {ratio:.3f} outside [{policy.VOL_RATIO_LOW}, {policy.VOL_RATIO_HIGH}]")

    lv_ref = np.log1p(ref["volume"].astype(float).to_numpy())
    lv_rec = np.log1p(recent["volume"].astype(float).to_numpy()[-policy.VOLUME_RECENT_WINDOW:])
    sd_lv = float(np.std(lv_ref, ddof=1))
    shift = _f(abs(lv_rec.mean() - lv_ref.mean()) / sd_lv) if sd_lv > 0 else None
    z_se = _f(abs(lv_rec.mean() - lv_ref.mean()) / (sd_lv / math.sqrt(len(lv_rec)))) if sd_lv > 0 else None
    trig = shift is not None and shift > policy.VOLUME_SHIFT_Z
    stats["volume_shift"] = {"value": shift, "mean_recent": float(lv_rec.mean()),
                             "mean_reference": float(lv_ref.mean()), "std_reference": sd_lv,
                             "z_standard_error": z_se, "triggered": bool(trig), "insufficient": False}
    if trig:
        reasons.append(f"log-volume shift {shift:.3f} ref-std > {policy.VOLUME_SHIFT_Z}")

    ks = ks_2samp(r_rec, r_ref)
    p = _f(ks.pvalue)
    trig = p is not None and p < policy.KS_PVALUE
    stats["ks_returns"] = {"value": p, "ks_statistic": _f(ks.statistic), "triggered": bool(trig),
                           "insufficient": False}
    if trig:
        reasons.append(f"KS p-value {p:.4g} < {policy.KS_PVALUE}")

    sk_rec, sk_ref = bowley_skew(r_rec), bowley_skew(r_ref)
    sk = _f(abs(sk_rec - sk_ref)) if sk_rec is not None and sk_ref is not None else None
    trig = sk is not None and sk > policy.SKEW_SHIFT_MAX
    stats["skew_shift"] = {"value": sk, "skew_recent": sk_rec, "skew_reference": sk_ref,
                           "method": "bowley_quartile", "triggered": bool(trig), "insufficient": False}
    if trig:
        reasons.append(f"skewness shift {sk:.3f} > {policy.SKEW_SHIFT_MAX}")
    return stats, reasons


def bowley_skew(x) -> float | None:
    """Robust (quartile) skewness in [-1, 1]; insensitive to a few extreme jumps."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 4:
        return None
    q1, q2, q3 = np.percentile(x, [25, 50, 75])
    return 0.0 if q3 == q1 else float((q3 + q1 - 2 * q2) / (q3 - q1))


def baseline_prob_at(history: pd.DataFrame, as_of: str) -> float | None:
    """Instructor-rule baseline at ``as_of``: UP fraction of the previous
    BASELINE_WINDOW labels resolved by as_of (valid history only), clipped."""
    h = history[history["date"].astype(str) <= as_of]
    c = h["close"].astype(float).to_numpy()
    if len(c) < 2:
        return None
    labels = (c[1:] > c[:-1]).astype(float)[-policy.BASELINE_WINDOW:]
    return float(np.clip(labels.mean(), *policy.BASELINE_CLIP))


def perf_drift_stats(history: pd.DataFrame, settled: list[dict]) -> tuple[dict, list[str]]:
    rows = [s for s in settled if s.get("probability_up") is not None and s.get("label") is not None]
    rows = rows[-policy.DRIFT_RECENT_WINDOW:]
    if len(rows) < policy.PERF_MIN_SETTLED:
        return {"perf_brier": {"value": None, "n_settled": len(rows), "triggered": False,
                               "insufficient": True}}, []
    pm, pb, ys = [], [], []
    for s in rows:
        b = baseline_prob_at(history, str(s["as_of"]))
        if b is None:
            continue
        pm.append(float(s["probability_up"]))
        pb.append(b)
        ys.append(float(s["label"]))
    if len(ys) < policy.PERF_MIN_SETTLED:
        return {"perf_brier": {"value": None, "n_settled": len(ys), "triggered": False,
                               "insufficient": True}}, []
    y = np.asarray(ys)
    bm = float(np.mean((np.asarray(pm) - y) ** 2))
    bb = float(np.mean((np.asarray(pb) - y) ** 2))
    trig = bm > bb + policy.PERF_BRIER_MARGIN
    st = {"perf_brier": {"value": bm - bb, "model_brier": bm, "baseline_brier": bb, "n_settled": len(ys),
                         "triggered": bool(trig), "insufficient": False}}
    reasons = [f"rolling Brier {bm:.4f} > baseline {bb:.4f} + {policy.PERF_BRIER_MARGIN}"] if trig else []
    return st, reasons


def split_windows(history: pd.DataFrame, trained_through: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    h = history.copy()
    h["date"] = h["date"].astype(str)
    h = h.sort_values("date").reset_index(drop=True)
    recent = h.tail(policy.DRIFT_RECENT_WINDOW)
    start = recent["date"].iloc[0] if len(recent) else None
    ref = h
    if trained_through:
        ref = ref[ref["date"] <= str(trained_through)]
    if start is not None:
        ref = ref[ref["date"] < start]
    return recent, ref.tail(policy.DRIFT_REFERENCE_WINDOW)


def check_drift(history: pd.DataFrame, trained_through: str | None, settled: list[dict],
                last_alert_event_index: int | None, event_index: int) -> DriftResult:
    recent, ref = split_windows(history, trained_through)
    stats, reasons = data_drift_stats(recent, ref)
    pst, preasons = perf_drift_stats(history, settled)
    stats.update(pst)
    reasons += preasons
    detected = any(v.get("triggered") for v in stats.values())
    cooldown_ok = (last_alert_event_index is None
                   or event_index - last_alert_event_index >= policy.DRIFT_COOLDOWN_EVENTS)
    actionable = bool(detected and cooldown_ok)
    window = {
        "recent_start": recent["date"].iloc[0] if len(recent) else None,
        "recent_end": recent["date"].iloc[-1] if len(recent) else None,
        "n_recent": int(len(recent)),
        "reference_start": ref["date"].iloc[0] if len(ref) else None,
        "reference_end": ref["date"].iloc[-1] if len(ref) else None,
        "n_reference": int(len(ref)),
        "trained_through": trained_through,
        "event_index": event_index,
        "last_alert_event_index": last_alert_event_index,
    }
    if detected and not actionable:
        reasons.append(f"cooldown: last actionable alert at event {last_alert_event_index}")
    return DriftResult(detected=bool(detected), actionable=actionable, statistics=stats,
                       thresholds=thresholds(), window=window, reasons=reasons)
