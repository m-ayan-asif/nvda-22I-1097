"""Local JSONL evidence logs, agent trace, and central evidence outbox."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from nvda.client import MarketClient, Result, serialize
from nvda.store import StateStore
from nvda.timeutil import utc_now_iso

log = logging.getLogger(__name__)

ACTIONS = frozenset({
    "FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
    "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR",
})
PREDICTION_LOG_FIELDS = ("timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no",
                         "payload", "http_status", "receipt", "error")
EVIDENCE_MAX_BYTES = 60 * 1024  # stay well under the 64 KiB server limit
EVIDENCE_ID_MAX = 128
_SECRET_KEY = re.compile(r"token|secret|password|passwd|webhook|authorization|api[_-]?key", re.I)


def to_jsonable(obj: Any) -> Any:
    """Recursively convert to strict-JSON-safe values (NaN/inf -> None, numpy -> python)."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    item = getattr(obj, "item", None)  # numpy scalars
    if callable(item):
        try:
            return to_jsonable(item())
        except Exception:  # noqa: BLE001
            pass
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        return to_jsonable(tolist())
    return str(obj)


def scrub(obj: Any, secrets: tuple[str, ...] = ()) -> Any:
    """Drop secret-looking keys and replace any secret string values with ***."""
    if isinstance(obj, dict):
        return {k: ("***" if _SECRET_KEY.search(k) else scrub(v, secrets)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v, secrets) for v in obj]
    if isinstance(obj, str):
        for s in secrets:
            if s and s in obj:
                obj = obj.replace(s, "***")
        return obj
    return obj


class JsonlLog:
    """Append-only UTF-8 JSON Lines file; each append is flushed and fsynced."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, obj: dict) -> None:
        line = json.dumps(to_jsonable(obj), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as fh:
            return [json.loads(x) for x in fh if x.strip()]


class PredictionLog:
    """predictions.jsonl: one record per attempted POST /v1/predictions."""

    def __init__(self, path: str | Path, roll_no: str | None, secrets: tuple[str, ...] = ()):
        self.log = JsonlLog(path)
        self.roll_no = roll_no
        self._secrets = secrets

    def record(self, session_id: str | None, event_id: str | None, attempt_no: int,
               payload: dict, result: Result) -> dict:
        rec = {
            "timestamp_utc": utc_now_iso(),
            "roll_no": self.roll_no,
            "session_id": session_id,
            "event_id": event_id,
            "attempt_no": int(attempt_no),
            "payload": payload,
            "http_status": result.http_status,
            "receipt": result.body if result.ok else None,
            "error": scrub(result.error, self._secrets) if result.error else None,
        }
        self.log.append(rec)
        return rec

    def on_attempt(self, session_id: str | None, event_id: str | None,
                   payload: dict) -> Callable[[int, Result], dict]:
        """Callback suitable for ``send_with_retry(on_attempt=...)``."""
        return lambda n, res: self.record(session_id, event_id, n, payload, res)


def _shrink(obj: Any, max_items: int, max_str: int) -> tuple[Any, bool]:
    truncated = False
    if isinstance(obj, dict):
        out = {}
        for i, (k, v) in enumerate(obj.items()):
            if i >= max_items * 4:
                truncated = True
                break
            out[k], t = _shrink(v, max_items, max_str)
            truncated |= t
        return out, truncated
    if isinstance(obj, list):
        items = obj[:max_items]
        out = []
        for v in items:
            sv, t = _shrink(v, max_items, max_str)
            out.append(sv)
            truncated |= t
        return out, truncated or len(obj) > max_items
    if isinstance(obj, str) and len(obj) > max_str:
        return obj[:max_str] + "...", True
    return obj, False


def fit_details(envelope: dict, max_bytes: int = EVIDENCE_MAX_BYTES) -> dict:
    """Return envelope whose serialized body is < max_bytes, shrinking details."""
    if len(serialize(envelope)) < max_bytes:
        return envelope
    details = envelope["details"]
    for max_items, max_str in ((200, 4000), (50, 1000), (20, 300), (5, 100), (2, 40)):
        shrunk, _ = _shrink(details, max_items, max_str)
        shrunk = dict(shrunk) if isinstance(shrunk, dict) else {"value": shrunk}
        shrunk["truncated"] = True
        cand = {**envelope, "details": shrunk}
        if len(serialize(cand)) < max_bytes:
            return cand
    keys = list(details)[:50] if isinstance(details, dict) else []
    return {**envelope, "details": {"truncated": True, "keys": [str(k)[:64] for k in keys]}}


class AgentTrace:
    """agent_events.jsonl writer; in replay mode also enqueues central evidence."""

    def __init__(self, settings, store: StateStore | None, metrics: Any = None):
        self.settings = settings
        self.store = store
        self.metrics = metrics
        self.events_log = JsonlLog(Path(settings.evidence_path) / "agent_events.jsonl")
        self._secrets = tuple(s for s in (getattr(settings, "market_api_token", None),
                                          os.environ.get("SLACK_WEBHOOK_URL")) if s)
        self._lock = threading.Lock()

    @property
    def central_enabled(self) -> bool:
        return bool(self.settings.is_replay and self.store is not None)

    def _evidence_id(self, session_id: str | None, event_id: str | None, action: str) -> str:
        scope = event_id or "session"
        seq = self.store.incr(f"evseq:{session_id or ''}:{scope}:{action}")
        suffix = f"-{action}-{seq:02d}"
        return scope[: EVIDENCE_ID_MAX - len(suffix)] + suffix

    def record(self, action: str, outcome: str, event_id: str | None = None,
               model_version: str | None = None, details: dict | None = None,
               session_id: str | None = None) -> str | None:
        """Append a local trace record; in replay, enqueue the central envelope.
        Returns the evidence_id (None in offline mode)."""
        if action not in ACTIONS:
            raise ValueError(f"invalid agent action {action!r}")
        outcome = str(outcome) if outcome else "UNKNOWN"
        session_id = session_id if session_id is not None else self.settings.session_id
        clean = scrub(to_jsonable(dict(details or {})), self._secrets)
        ts = utc_now_iso()
        with self._lock:
            evidence_id = None
            if self.central_enabled:
                evidence_id = self._evidence_id(session_id, event_id, action)
            rec = {
                "timestamp_utc": ts, "roll_no": self.settings.roll_no, "session_id": session_id,
                "event_id": event_id, "action": action, "outcome": outcome,
                "model_version": model_version, "details": clean,
            }
            if evidence_id:
                rec["evidence_id"] = evidence_id
            self.events_log.append(rec)
            if evidence_id:
                env = {
                    "schema_version": "1.0", "roll_no": self.settings.roll_no,
                    "session_id": session_id, "event_id": event_id, "evidence_id": evidence_id,
                    "timestamp_utc": ts, "action": action, "outcome": outcome,
                    "model_version": model_version, "details": clean,
                }
                self.store.enqueue_evidence(evidence_id, session_id, fit_details(env))
        return evidence_id


class EvidenceOutbox:
    """Delivers queued evidence to POST /v1/agent-events until the evidence cutoff."""

    def __init__(self, client: MarketClient, store: StateStore, receipts_log: JsonlLog,
                 deadline_provider: Callable[[], datetime | None] = lambda: None,
                 interval: float = 2.0, batch: int = 50):
        self.client = client
        self.store = store
        self.receipts_log = receipts_log
        self.deadline_provider = deadline_provider
        self.interval = interval
        self.batch = batch
        self._stopping = False
        self._auth_blocked: set[tuple[str, str]] = set()
        self._next_attempt: dict[tuple[str, str], float] = {}  # (session, evidence_id) -> monotonic

    def _past_deadline(self) -> bool:
        dl = self.deadline_provider()
        return dl is not None and datetime.now(UTC) >= dl

    def flush_once(self) -> int:
        """Try each pending item once. Returns number delivered."""
        if self._past_deadline():
            return 0
        delivered = 0
        now = time.monotonic()
        due = [i for i in self.store.pending_evidence()
               if self._next_attempt.get((i["session_id"] or "", i["evidence_id"]), 0.0) <= now]
        for item in due[: self.batch]:
            payload = item["payload"]
            key = (item["session_id"] or "", item["evidence_id"])
            sid = item["session_id"] or ""
            res = self.client.post_agent_event(payload)
            self.receipts_log.append({
                "timestamp_utc": utc_now_iso(), "evidence_id": item["evidence_id"], "payload": payload,
                "http_status": res.http_status, "receipt": res.body if res.ok else None,
                "error": res.error,
            })
            if res.ok:
                self.store.mark_evidence(item["evidence_id"], res.body, None, session_id=sid)
                self._next_attempt.pop(key, None)
                self._auth_blocked.discard(key)
                delivered += 1
            elif res.retryable or res.http_status in (401, 403):
                # transient, or auth/config error: stays PENDING (retried later / after restart)
                self.store.mark_evidence(item["evidence_id"], None, res.error, final=False, session_id=sid)
                delay = res.retry_after if res.retry_after is not None else self.interval
                if res.http_status in (401, 403):
                    delay = max(delay, 30.0)
                    self._auth_blocked.add(key)
                self._next_attempt[key] = time.monotonic() + delay
                if res.http_status in (429, 503) or res.http_status is None:
                    break  # back off; try the rest on the next tick
            else:  # 409 / 413 / 422 / other contract errors: final
                self.store.mark_evidence(item["evidence_id"], None, res.error, final=True, session_id=sid)
        self._update_metric()
        return delivered

    def _update_metric(self) -> None:
        try:
            from nvda import metrics  # optional, written by another step
            g = getattr(metrics, "EVIDENCE_OUTBOX_PENDING", None) or getattr(
                metrics, "nvda_evidence_outbox_pending", None)
            if g is not None:
                g.set(self.store.count_pending_evidence())
        except Exception:  # noqa: BLE001
            pass

    def stop(self) -> None:
        """Ask run() to exit once the queue is drained (or the deadline passes)."""
        self._stopping = True

    async def run(self) -> None:
        while True:
            try:
                await asyncio.to_thread(self.flush_once)
            except Exception as exc:  # noqa: BLE001 - never crash the agent
                log.warning("evidence flush failed: %s", type(exc).__name__)
            if self._past_deadline():
                return
            if self._stopping and self.store.count_pending_evidence() <= len(self._auth_blocked):
                return
            await asyncio.sleep(self.interval)
