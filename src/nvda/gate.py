"""Quality gate: decides whether a trained candidate may replace the incumbent.

Criteria (thresholds frozen in nvda.policy):
1. candidate holdout probabilities/Brier finite and within [0, 1];
2. candidate trained_through <= last history date (no future data);
3. candidate holdout Brier <= baseline Brier + GATE_MAX_DELTA_VS_BASELINE,
   baseline = point-in-time historical UP rate over the previous BASELINE_WINDOW
   labels, evaluated on the same holdout rows;
4. if a real incumbent (not baseline-fallback) exists: candidate Brier <=
   incumbent Brier (same holdout rows) + GATE_MAX_DELTA_VS_INCUMBENT.

Note: the incumbent may have been fit on some holdout rows (in-sample), which
can only make it look better -> conservative for promotion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from nvda import policy

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

    from nvda.registry import ServingModel
    from nvda.train import Candidate


@dataclass
class GateResult:
    passed: bool
    criteria: dict
    candidate: dict
    incumbent: dict
    baseline: dict
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "criteria": self.criteria, "candidate": self.candidate,
                "incumbent": self.incumbent, "baseline": self.baseline, "reasons": self.reasons}


def brier(p: np.ndarray, y: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.mean((p - y) ** 2))


def _finite01(x: Any) -> bool:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and 0.0 <= v <= 1.0


def baseline_probs(y_all: np.ndarray, start: int) -> np.ndarray:
    """Point-in-time baseline for rows start..end: UP rate over the prior BASELINE_WINDOW labels."""
    y_all = np.asarray(y_all, dtype=float)
    out = []
    for i in range(start, len(y_all)):
        past = y_all[max(0, i - policy.BASELINE_WINDOW):i]
        p = float(np.mean(past)) if len(past) else 0.5
        out.append(float(np.clip(p, *policy.BASELINE_CLIP)))
    return np.asarray(out)


def build_holdout(history: "pd.DataFrame") -> tuple["pd.DataFrame", np.ndarray, list[str], np.ndarray]:
    """Returns (X_holdout, y_holdout, holdout_dates, y_all).

    History is validated first exactly as nvda.train does (validate_bars on the
    bars, keep only valid rows) so the gate's holdout rows match the candidate's.
    """
    from nvda.data import frame_to_bars
    from nvda.features import training_frame
    from nvda.validation import validate_bars

    valid = validate_bars(frame_to_bars(history), None).valid
    X, y, dates, _tt = training_frame(valid)
    y_all = np.asarray(y, dtype=float)
    if len(y_all) == 0:
        raise ValueError("no complete labeled feature rows for holdout")
    n = min(policy.GATE_HOLDOUT, len(y_all))
    return X.iloc[-n:], y_all[-n:], [str(d)[:10] for d in list(dates)[-n:]], y_all


def _model_probs(model: Any, feature_columns: list | None, X: "pd.DataFrame") -> np.ndarray:
    Xi = X[list(feature_columns)] if feature_columns else X
    p = np.asarray(model.predict_proba(Xi), dtype=float)
    if p.ndim == 2:
        p = p[:, 1]
    if not np.all(np.isfinite(p)):
        raise ValueError("non-finite probabilities")
    return np.clip(p, *policy.PROB_CLIP)


def _incumbent_probs(incumbent: "ServingModel", X: "pd.DataFrame") -> np.ndarray:
    return _model_probs(incumbent.model, incumbent.feature_columns, X)


def _score_candidate_artifact(candidate: "Candidate", Xh, yh) -> tuple[float, float, float]:
    import joblib

    art = joblib.load(candidate.artifact_path)
    model, cols = (art.get("model"), art.get("feature_columns")) if isinstance(art, dict) else (art, None)
    p = _model_probs(model, cols, Xh)
    return brier(p, yh), float(p.min()), float(p.max())


def quality_gate(
    candidate: "Candidate",
    incumbent: "ServingModel | None",
    history: "pd.DataFrame",
    *,
    holdout: tuple | None = None,
) -> GateResult:
    """``holdout`` = optional precomputed build_holdout() tuple (tests / reuse)."""
    reasons: list[str] = []
    criteria: dict[str, dict] = {}
    hm = dict(candidate.holdout_metrics or {})
    cand_brier = hm.get("brier")

    # Gate holdout (validated history, last GATE_HOLDOUT labeled rows)
    holdout_info: dict = {}
    try:
        Xh, yh, hdates, y_all = holdout if holdout is not None else build_holdout(history)
        holdout_info = {"n": int(len(yh)), "start": hdates[0] if hdates else None,
                        "end": hdates[-1] if hdates else None}
    except Exception as exc:
        Xh = yh = y_all = None
        reasons.append(f"holdout_unavailable: {exc}")

    # 0. candidate evaluated on the same holdout rows as incumbent/baseline.
    # Preferred: the candidate's out-of-sample holdout Brier (model fit before the
    # holdout) after checking its start/end equal the gate's. If train did not
    # record the window, score the saved artifact on the gate holdout instead
    # (in-sample for the refit artifact -> recorded as such).
    c_start, c_end = hm.get("start"), hm.get("end")
    brier_source = "candidate.holdout_metrics (out-of-sample)"
    if c_start is not None or c_end is not None:
        g_start, g_end = holdout_info.get("start"), holdout_info.get("end")
        match = bool(yh is not None and str(c_start)[:10] == g_start and str(c_end)[:10] == g_end
                     and int(hm.get("n", len(yh))) == len(yh))
        criteria["holdout_matches_gate"] = {"value": {"start": c_start, "end": c_end, "n": hm.get("n")},
                                            "threshold": holdout_info, "passed": match}
        if not match:
            reasons.append(f"holdout_mismatch: candidate {c_start}..{c_end} != gate "
                           f"{holdout_info.get('start')}..{holdout_info.get('end')}")
    elif yh is not None:
        try:
            cand_brier, pmin, pmax = _score_candidate_artifact(candidate, Xh, yh)
            hm.update(brier=cand_brier, prob_min=pmin, prob_max=pmax)
            brier_source = "artifact scored on gate holdout (in-sample for refit artifact)"
        except Exception as exc:
            cand_brier = None
            reasons.append(f"candidate_unscorable: {exc}")
    criteria["candidate_brier_source"] = {"value": brier_source, "passed": True}

    # 1. finite & in range
    range_ok = _finite01(cand_brier)
    for k in ("prob_min", "prob_max", "p_min", "p_max"):
        if k in hm:
            range_ok = range_ok and _finite01(hm[k])
    if hm.get("n_nonfinite"):
        range_ok = False
    criteria["probabilities_finite_in_range"] = {"value": range_ok, "threshold": "finite and in [0,1]",
                                                 "passed": range_ok}
    if not range_ok:
        reasons.append("candidate holdout probabilities/Brier not finite or outside [0,1]")

    # 2. no future data
    last_date = str(history["date"].max())[:10] if len(history) else None
    tt = str(candidate.trained_through)[:10] if candidate.trained_through else None
    tt_ok = bool(tt and last_date and tt <= last_date)
    criteria["trained_through_le_history"] = {"value": tt, "threshold": last_date, "passed": tt_ok}
    if not tt_ok:
        reasons.append(f"trained_through {tt} exceeds last history date {last_date}")


    # 3. vs baseline
    baseline: dict = {"brier": None, "window": policy.BASELINE_WINDOW, **holdout_info}
    if yh is not None and len(yh):
        bp = baseline_probs(y_all, len(y_all) - len(yh))
        baseline["brier"] = brier(bp, yh)
    b_thr = None if baseline["brier"] is None else baseline["brier"] + policy.GATE_MAX_DELTA_VS_BASELINE
    b_ok = bool(range_ok and b_thr is not None and float(cand_brier) <= b_thr)
    criteria["brier_vs_baseline"] = {"value": cand_brier, "baseline": baseline["brier"],
                                     "delta": policy.GATE_MAX_DELTA_VS_BASELINE, "threshold": b_thr, "passed": b_ok}
    if not b_ok:
        reasons.append(f"candidate Brier {cand_brier} > baseline threshold {b_thr}")

    # 4. vs incumbent
    inc: dict = {"version": None, "kind": None, "brier": None, "sha256": None}
    if incumbent is not None:
        inc.update(version=incumbent.version, kind=incumbent.kind, sha256=incumbent.sha256)
    if incumbent is not None and incumbent.kind != "baseline-fallback":
        i_ok = False
        i_thr = None
        try:
            ip = _incumbent_probs(incumbent, Xh)
            inc["brier"] = brier(ip, yh)
            i_thr = inc["brier"] + policy.GATE_MAX_DELTA_VS_INCUMBENT
            i_ok = bool(range_ok and float(cand_brier) <= i_thr)
            if not i_ok:
                reasons.append(f"candidate Brier {cand_brier} > incumbent threshold {i_thr}")
        except Exception as exc:
            # Fail closed: a real incumbent we cannot score must not be replaced blindly.
            inc["error"] = str(exc)
            i_ok = False
            reasons.append(f"incumbent_unscorable: {exc}")
        criteria["brier_vs_incumbent"] = {"value": cand_brier, "incumbent": inc["brier"],
                                          "delta": policy.GATE_MAX_DELTA_VS_INCUMBENT, "threshold": i_thr,
                                          "passed": i_ok, "applied": True}
    else:
        criteria["brier_vs_incumbent"] = {"applied": False, "passed": True,
                                          "note": "no incumbent or incumbent is baseline-fallback"}

    passed = all(c["passed"] for c in criteria.values())
    cand = {"version": candidate.version, "model_sha256": candidate.model_sha256,
            "trained_through": tt, "data_version": candidate.data_version,
            "mlflow_run_id": candidate.mlflow_run_id, "holdout_metrics": hm, "holdout": holdout_info}
    if passed:
        reasons = ["all criteria passed"]
    return GateResult(passed=passed, criteria=criteria, candidate=cand, incumbent=inc,
                      baseline=baseline, reasons=reasons)
