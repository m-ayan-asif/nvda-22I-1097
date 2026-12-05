"""Prometheus metrics (default registry).

prometheus_client appends ``_total`` to Counter names on exposition, so the
counters below are declared without the suffix; exposed names are exactly the
ones required by the lab README (verified in tests/test_api.py).
"""
from __future__ import annotations

import prometheus_client
from prometheus_client import Counter, Gauge, Histogram

# No *_created series (must run before any metric is created).
prometheus_client.disable_created_metrics()

# ---- Required -----------------------------------------------------------------
PREDICTIONS = Counter(
    "nvda_predictions",
    "Accepted (receipted) central prediction records by status",
    ["status"],
)
DATA_VALIDATION_FAILURES = Counter(
    "nvda_data_validation_failures",
    "Bars rejected by data validation (one increment per invalid/conflicting bar)",
)
DRIFT_DETECTED = Gauge("nvda_drift_detected", "1 if drift/bias currently detected, else 0")
MODEL_RETRAINS = Counter(
    "nvda_model_retrains",
    "Retraining attempts by outcome (promoted|rejected|failed|blocked)",
    ["outcome"],
)
PREDICTION_LATENCY = Histogram(
    "nvda_prediction_latency_seconds",
    "Event processing duration from event observed to decision persisted/submitted (excl. polling)",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0),
)
SUBMISSION_FAILURES = Counter(
    "nvda_submission_failures",
    "Prediction submissions that failed (transport error or non-2xx final response)",
)

# ---- Extras -------------------------------------------------------------------
FALLBACK_ACTIVE = Gauge("nvda_fallback_active", "1 if serving model is not the champion (previous/baseline)")
MODEL_INFO = Gauge("nvda_model_info", "Serving model identity (value always 1)", ["version", "sha", "kind"])
DATA_QUALITY_INVALID_RATIO = Gauge("nvda_data_quality_invalid_ratio", "Share of recent events whose snapshot failed validation")
DRIFT_STATISTIC = Gauge("nvda_drift_statistic", "Latest drift statistic values", ["name"])
for _n in ("vol_ratio", "volume_shift", "ks_returns", "skew_shift"):
    DRIFT_STATISTIC.labels(name=_n).set(0.0)
ROLLING_BRIER = Gauge("nvda_rolling_brier", "Rolling Brier score on matured labels", ["model"])
EVIDENCE_OUTBOX_PENDING = Gauge("nvda_evidence_outbox_pending", "Central evidence records awaiting delivery")
AGENT_LAST_POLL = Gauge("nvda_agent_last_poll_timestamp_seconds", "Unix time of the agent's last session poll")
SERVICE_READY = Gauge("nvda_ready", "1 if /ready would return 200")

PREDICTION_STATUSES = ("PREDICTED", "ABSTAINED")
RETRAIN_OUTCOMES = ("promoted", "rejected", "failed", "blocked")

# Pre-initialise labelled series so they are exposed as 0 before the first event.
for _s in PREDICTION_STATUSES:
    PREDICTIONS.labels(status=_s)
for _o in RETRAIN_OUTCOMES:
    MODEL_RETRAINS.labels(outcome=_o)
for _m in ("model", "baseline"):
    ROLLING_BRIER.labels(model=_m)
DRIFT_DETECTED.set(0)
FALLBACK_ACTIVE.set(0)
EVIDENCE_OUTBOX_PENDING.set(0)
SERVICE_READY.set(0)


def set_model_info(version: str | None, sha: str | None, kind: str | None) -> None:
    """Expose exactly one nvda_model_info series for the serving model."""
    MODEL_INFO.clear()
    if version:
        MODEL_INFO.labels(version=version, sha=(sha or "")[:12], kind=kind or "").set(1)
    FALLBACK_ACTIVE.set(0 if kind in (None, "champion") else 1)


def record_prediction(status: str) -> None:
    PREDICTIONS.labels(status=status).inc()


def record_retrain(outcome: str) -> None:
    MODEL_RETRAINS.labels(outcome=outcome).inc()
