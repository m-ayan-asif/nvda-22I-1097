"""Autonomous replay agent: poll -> FETCH -> VALIDATE -> DRIFT_CHECK -> PREDICT/ABSTAIN -> SUBMIT,
plus drift-triggered retraining behind the quality gate. See docs/AGENT.md.

Entry points:
* ``build_agent(settings)`` / ``Agent.from_settings(settings)`` (used by ``nvda.api``)
* ``python -m nvda.agent train`` - train on the currently visible history (state store,
  falling back to the dev CSV), gate against the incumbent and promote on pass
  (``make train``).
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import concurrent.futures
import json
import logging
import math
import multiprocessing
import threading
import time
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nvda import metrics as metrics_mod
from nvda import policy
from nvda.client import DEADLINE_MARGIN_S, MarketClient, Result, send_with_retry
from nvda.config import ConfigError, Settings, load_settings
from nvda.data import canonical_sha256, frame_to_bars, load_dataset
from nvda.drift import DriftResult, baseline_prob_at, check_drift
from nvda.evidence import AgentTrace, EvidenceOutbox, JsonlLog, PredictionLog
from nvda.features import latest_features, training_frame
from nvda.gate import quality_gate
from nvda.history import merge_history
from nvda.model import predict_proba_up
from nvda.registry import ModelRegistry, ModelUnavailable, PromotionError, ServingModel
from nvda.store import StateStore
from nvda.timeutil import parse_utc, utc_now_iso
from nvda.train import InsufficientDataError, train_candidate
from nvda.validation import validate_bars

log = logging.getLogger("nvda.agent")

STATES = ("STARTING", "CONFIG_ERROR", "OFFLINE_READY", "WAITING", "PROCESSING", "SUBMITTED",
          "CLOSED", "FINISHED", "ERROR")
# validation rules that summarise other issues or are harmless (not counted as failed bars)
_NON_FAILURE_RULES = {"duplicate_identical", "not_ascending", "as_of_mismatch", "latest_invalid"}
_RETRYABLE_DECISION_STATUSES = {"PENDING", "FAILED"}
DECIDE_TIME_S = 1.0  # time reserved to decide + submit after the last fetch attempt
FETCH_MARGIN_S = DEADLINE_MARGIN_S + DECIDE_TIME_S


def _now() -> datetime:
    return datetime.now(UTC)


def _empty_history() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in
                         ("date", "open", "high", "low", "close", "volume")}).astype({"date": "object"})


def _valid_history(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return _empty_history()
    v = validate_bars(frame_to_bars(df), None).valid.copy()
    v["date"] = v["date"].astype(str)
    return v.sort_values("date").reset_index(drop=True)


def _new_labels_since(history: pd.DataFrame, trained_through: str | None) -> int:
    if history.empty:
        return 0
    if not trained_through:
        return max(0, len(history) - 1)
    return int((history["date"].astype(str) > str(trained_through)).sum())


def _labeled_rows(history: pd.DataFrame) -> int:
    if len(history) < 2:
        return 0
    X, _y, _d, _tt = training_frame(history)
    return int(min(len(X), policy.TRAIN_WINDOW))


def blend_weight(model_kind: str | None, p_baseline: float | None, shrink_active: bool) -> tuple[float, bool]:
    """Effective baseline weight and whether the drift shrink raised it.

    Always-on blend BASE_BLEND_WEIGHT; while a drift alert is active
    max(BASE_BLEND_WEIGHT, DRIFT_SHRINK_WEIGHT). A baseline-fallback model already
    outputs the baseline, so it is never blended again (weight 0)."""
    if p_baseline is None or model_kind == "baseline-fallback":
        return 0.0, False
    w = policy.BASE_BLEND_WEIGHT
    if shrink_active and policy.DRIFT_SHRINK_WEIGHT > w:
        return policy.DRIFT_SHRINK_WEIGHT, True
    return w, False


class Agent:
    def __init__(self, settings: Settings, registry: ModelRegistry | None = None,
                 store: StateStore | None = None, client: MarketClient | None = None,
                 metrics: Any = metrics_mod, *, transport: Any = None, poll_interval: float | None = None,
                 use_process: bool = True, outbox_interval: float | None = None):
        self.settings = settings
        self.metrics = metrics or metrics_mod
        self.registry = registry
        self.store = store
        self.client = client
        self._transport = transport
        self._poll_override = poll_interval
        self._use_process = use_process
        self._outbox_interval = outbox_interval
        self.state = "STARTING"
        self.last_action: str | None = None
        self.last_event_id: str | None = None
        self.last_receipt_id: str | None = None
        self.drift_detected = False
        self.config_error: str | None = None
        self.serving: ServingModel | None = None
        self._latest_payload: dict | None = None
        self._serving_lock = threading.RLock()
        self._history_lock = threading.RLock()
        self._history: pd.DataFrame = _empty_history()
        self._stop_event: asyncio.Event | None = None
        self._stopping = False
        self._retrain_task: asyncio.Task | None = None
        self._pool: concurrent.futures.ProcessPoolExecutor | None = None
        self._outbox: EvidenceOutbox | None = None
        self._outbox_task: asyncio.Task | None = None
        self._evidence_deadline: datetime | None = None
        self._warmup_done = False
        self._closed_retry_done: set[str] = set()
        self._mismatch_logged: set[str] = set()
        self.trace: AgentTrace | None = None
        self.plog: PredictionLog | None = None

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_settings(cls, settings: Settings, **kw: Any) -> "Agent":
        return cls(settings, **kw)

    # ------------------------------------------------------------------ public API
    @property
    def latest_payload(self) -> dict | None:
        return self._latest_payload

    def is_ready(self) -> bool:
        return self.serving is not None and self.state not in ("STARTING", "CONFIG_ERROR", "ERROR")

    def status(self) -> dict:
        s = self.serving
        pending = None
        try:
            pending = bool(self.store.get("retrain_pending")) if self.store else None
        except Exception:  # noqa: BLE001
            pass
        return {
            "roll_no": self.settings.roll_no,
            "last_event_id": self.last_event_id,
            "state": self.state,
            "last_action": self.last_action,
            "model_version": s.version if s else None,
            "drift_detected": bool(self.drift_detected),
            "last_receipt_id": self.last_receipt_id,
            "data_mode": self.settings.data_mode,
            "session_id": self.settings.session_id,
            "serving_kind": s.kind if s else None,
            "model_sha256": s.sha256 if s else None,
            "trained_through": s.trained_through if s else None,
            "retrain_running": bool(self._retrain_task and not self._retrain_task.done()),
            "retrain_pending": pending,
            "config_error": self.config_error,
        }

    def stop(self) -> None:
        self._stopping = True
        if self._stop_event is not None:
            self._stop_event.set()
        if self._outbox is not None:
            self._outbox.stop()

    # ------------------------------------------------------------------ helpers
    def _record(self, action: str, outcome: str, event_id: str | None = None,
                details: dict | None = None, session_id: str | None = None,
                model_version: str | None = "__serving__") -> str | None:
        if model_version == "__serving__":
            model_version = self.serving.version if self.serving else None
        self.last_action = action
        if self.trace is None:
            return None
        try:
            return self.trace.record(action, outcome, event_id=event_id, model_version=model_version,
                                     details=details, session_id=session_id)
        except Exception as exc:  # noqa: BLE001 - evidence must never break the loop
            log.warning("trace record failed: %s", exc)
            return None

    def _set_serving(self, serving: ServingModel) -> None:
        with self._serving_lock:
            self.serving = serving
        try:
            self.metrics.set_model_info(serving.version, serving.sha256, serving.kind)
        except Exception:  # noqa: BLE001
            pass

    def _history_copy(self) -> pd.DataFrame:
        with self._history_lock:
            return self._history.copy()

    def _set_history(self, df: pd.DataFrame) -> None:
        df = _valid_history(df)
        with self._history_lock:
            self._history = df
        self.store.replace_history(df)

    async def _sleep(self, seconds: float) -> None:
        if self._stop_event is None:
            await asyncio.sleep(seconds)
            return
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=max(0.0, seconds))
        except TimeoutError:
            pass

    # ------------------------------------------------------------------ startup
    def _open_local(self) -> None:
        ev = Path(self.settings.evidence_path)
        ev.mkdir(parents=True, exist_ok=True)
        (ev / "snapshots").mkdir(exist_ok=True)
        if self.store is None:
            self.store = StateStore(ev / "state.db")
        if self.registry is None:
            self.registry = ModelRegistry(self.settings.models_dir, self.settings.mlflow_tracking_uri)
        secrets = tuple(s for s in (self.settings.market_api_token,) if s)
        self.trace = AgentTrace(self.settings, self.store, self.metrics)
        self.plog = PredictionLog(ev / "predictions.jsonl", self.settings.roll_no, secrets)
        latest = self.store.latest_decision()
        if latest:
            self._latest_payload = latest["payload"]
            if latest.get("receipt"):
                self.last_receipt_id = latest["receipt"].get("receipt_id")

    def _startup(self) -> None:
        """Load + merge history, bootstrap a champion if none, load the serving model."""
        csv = _empty_history()
        try:
            csv = _valid_history(load_dataset(self.settings.dataset_path))
        except Exception as exc:  # noqa: BLE001 - replay can live on warm-up bars
            log.warning("dataset %s not loadable: %s", self.settings.dataset_path, exc)
        stored = self.store.load_history()
        if len(stored):
            stored["date"] = stored["date"].astype(str)
            merged = merge_history(csv, stored, set(stored["date"])) if len(csv) else stored
        else:
            merged = csv
        self._set_history(merged)
        hist = self._history_copy()

        serving = None
        cur = self.registry.current()
        if cur and cur.get("champion"):
            try:
                serving = self.registry.load_serving(hist if len(hist) else None)
            except Exception as exc:  # noqa: BLE001
                log.error("cannot load serving model: %s", exc)
        if serving is None or serving.kind == "baseline-fallback":
            serving = self._bootstrap(hist) or serving
        if serving is None and len(hist) >= 2:
            try:
                serving = self.registry.load_serving(hist)
            except ModelUnavailable as exc:
                log.error("no model available: %s", exc)
        if serving is not None:
            self._set_serving(serving)

    def _bootstrap(self, hist: pd.DataFrame) -> ServingModel | None:
        """Initial training when the registry has no champion. Bootstrap promotion is
        not gated against an incumbent (there is none); the gate still runs and is
        recorded (baseline comparison), see DECISIONS.md."""
        try:
            cand = train_candidate(hist, self.settings.models_dir, "bootstrap", self._data_version(hist))
        except InsufficientDataError as exc:
            self._record("TRAIN", "BLOCKED", details={"reason": "bootstrap", "error": str(exc)},
                         model_version=None)
            return None
        except Exception as exc:  # noqa: BLE001
            self._record("ERROR", "BOOTSTRAP_TRAIN_FAILED", details={"error": str(exc)[:500]},
                         model_version=None)
            return None
        self._record("TRAIN", "SUCCEEDED", details=self._train_details(cand, "bootstrap", None),
                     model_version=cand.version)
        try:
            gate = quality_gate(cand, None, hist)
            gd = gate.to_dict()
        except Exception as exc:  # noqa: BLE001
            gd = {"error": str(exc)[:300]}
        self._record("QUALITY_CHECK", "RECORDED_BOOTSTRAP", details={"gate": gd, "bootstrap": True,
                     "note": "initial champion: no incumbent; promoted regardless of gate"},
                     model_version=cand.version)
        try:
            serving = self.registry.promote(cand, reason="bootstrap")
        except PromotionError as exc:
            self._record("ERROR", "PROMOTION_FAILED", details={"error": str(exc)}, model_version=cand.version)
            return None
        self._record("PROMOTE", "PROMOTED", details={
            "reason": "bootstrap", "old_version": None, "old_sha256": None, "new_version": serving.version,
            "new_sha256": serving.sha256, "serving_verified": serving.sha256 == cand.model_sha256,
            "trained_through": serving.trained_through}, model_version=serving.version)
        return serving

    @staticmethod
    def _data_version(hist: pd.DataFrame) -> str | None:
        sha = canonical_sha256(frame_to_bars(hist)) if len(hist) else None
        return f"history-sha256:{sha}" if sha else None

    @staticmethod
    def _train_details(cand, reason: str, trigger: str | None) -> dict:
        return {"reason": reason, "trigger_evidence_id": trigger, "candidate_version": cand.version,
                "model_sha256": cand.model_sha256, "artifact": cand.artifact_path,
                "data_version": cand.data_version, "data_sha256": cand.data_sha256,
                "label_cutoff": cand.trained_through, "trained_through": cand.trained_through,
                "mlflow_run_id": cand.mlflow_run_id, "holdout_metrics": cand.holdout_metrics,
                "params": cand.params}

    def _maybe_reload_serving(self) -> None:
        """Pick up a champion promoted out-of-process (``python -m nvda.agent train``)."""
        try:
            cur = self.registry.current() or {}
            champ = cur.get("champion")
            if champ and (self.serving is None or self.serving.version != champ):
                with self._serving_lock:
                    if self._retrain_task and not self._retrain_task.done():
                        return
                    serving = self.registry.load_serving(self._history_copy())
                self._set_serving(serving)
                log.info("reloaded serving model %s", serving.version)
        except Exception as exc:  # noqa: BLE001
            log.warning("serving reload check failed: %s", exc)

    # ------------------------------------------------------------------ run
    async def run(self) -> None:
        self._stop_event = asyncio.Event()
        if self._stopping:
            self._stop_event.set()
        if self.settings.is_replay:
            try:
                self.settings.validate_replay()
            except ConfigError as exc:
                self.config_error = str(exc)
                self.state = "CONFIG_ERROR"
                log.error("CONFIG_ERROR: %s (health stays up, /ready=503, no polling)", exc)
                await self._stop_event.wait()
                return
        try:
            await asyncio.to_thread(self._open_local)
            await asyncio.to_thread(self._startup)
        except Exception as exc:  # noqa: BLE001
            self.state = "ERROR"
            log.exception("agent startup failed: %s", exc)
            await self._stop_event.wait()
            return
        if not self.settings.is_replay:
            try:
                await asyncio.to_thread(self._offline_predict)
                self.state = "OFFLINE_READY"
            except Exception as exc:  # noqa: BLE001
                self.state = "ERROR"
                log.exception("offline prediction failed: %s", exc)
            await self._stop_event.wait()
            return
        await self._run_replay()

    async def _run_replay(self) -> None:
        if self.client is None:
            self.client = MarketClient(self.settings.market_api_url, self.settings.market_api_token,
                                       transport=self._transport)
        interval = self._outbox_interval if self._outbox_interval is not None else 2.0
        self._outbox = EvidenceOutbox(self.client, self.store,
                                      JsonlLog(Path(self.settings.evidence_path) / "agent_receipts.jsonl"),
                                      deadline_provider=lambda: self._evidence_deadline, interval=interval)
        self._outbox_task = asyncio.create_task(self._outbox.run(), name="nvda-outbox")
        self.state = "WAITING"
        failures = 0
        finished = False
        while not self._stopping:
            wait = self._poll_interval(None)
            try:
                res = await asyncio.to_thread(self.client.get_session)
                try:
                    self.metrics.AGENT_LAST_POLL.set(time.time())
                except Exception:  # noqa: BLE001
                    pass
                if res.ok and isinstance(res.body, dict):
                    failures = 0
                    sess = res.body
                    wait = self._poll_interval(sess)
                    finished = await self._handle_session(sess)
                else:
                    failures += 1
                    log.warning("session poll failed: %s", res.error)
                    poll = self._poll_interval(None)
                    wait = max(poll, min(2 * poll, 10.0))
                    if res.retry_after:
                        wait = max(wait, res.retry_after)
                    if failures == 1:  # one ERROR trace per failure streak
                        outcome = "AUTH_FAILED" if res.http_status in (401, 403) else "SESSION_POLL_FAILED"
                        self._record("ERROR", outcome, details={"http_status": res.http_status,
                                     "error": res.error}, model_version=None)
            except Exception as exc:  # noqa: BLE001 - never die in the loop
                log.exception("poll iteration failed")
                self._record("ERROR", "LOOP_EXCEPTION", details={"error": f"{type(exc).__name__}: {exc}"[:500]})
            if finished:
                break
            await self._sleep(wait)
        # FINISHED (or stopping): resume a pending retrain, let it finish, then drain evidence until cutoff.
        if finished and not self._stopping and self.store.get("retrain_pending") and not (
                self._retrain_task is not None and not self._retrain_task.done()):
            p = self.store.get("retrain_pending") or {}
            self._schedule_retrain(p.get("reason", "pending"), p.get("trigger"), None, resumed=True)
        if self._retrain_task is not None and not self._stopping:
            try:
                await self._retrain_task
            except Exception:  # noqa: BLE001
                pass
        if self._outbox is not None:
            self._outbox.stop()
        if self._outbox_task is not None:
            if self._stopping:
                self._outbox_task.cancel()
            try:
                await self._outbox_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        if not self._stopping:
            await self._stop_event.wait()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def _poll_interval(self, sess: dict | None) -> float:
        if self._poll_override is not None:
            return self._poll_override
        if sess is not None:
            v = sess.get("poll_seconds")
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0:
                return float(v)
        return float(self.settings.poll_seconds)

    def _adopt_session(self, sid: str) -> None:
        """Hosted demo (URL-only connect): follow the session the API reports. Safe because
        decisions are keyed by (session_id, event_id) in the store, so a new session can never
        reuse or overwrite an earlier session's accepted decisions."""
        previous = self.settings.session_id
        self.settings = dataclasses.replace(self.settings, session_id=sid)
        for obj in (self.trace, self.plog, self._outbox):
            if obj is not None and hasattr(obj, "settings"):
                obj.settings = self.settings
        self._warmup_done = False
        self._closed_retry_done = set()
        self.last_event_id = None
        log.info("hosted demo: following session %r (was %r)", sid, previous)
        self._record("FETCH", "SESSION_ADOPTED", details={"session_id": sid, "previous_session_id": previous},
                     model_version=None, session_id=sid)

    # ------------------------------------------------------------------ phases
    async def _handle_session(self, sess: dict) -> bool:
        """Returns True when the session is FINISHED and processed."""
        sid = sess.get("session_id")
        if sid != self.settings.session_id and getattr(self.settings, "follow_session", False):
            if not isinstance(sid, str) or not sid.strip():
                self.state = "WAITING"
                return False  # hosted demo: no session reported yet, keep polling
            self._adopt_session(sid)
        if sid != self.settings.session_id:
            key = str(sid)
            if key not in self._mismatch_logged:
                self._mismatch_logged.add(key)
                self._record("ERROR", "SESSION_MISMATCH", details={"expected": self.settings.session_id,
                             "received": sid}, model_version=None)
            log.error("session_id mismatch: got %r expected %r; not submitting", sid, self.settings.session_id)
            return False
        ed = sess.get("evidence_deadline_utc")
        if ed:
            try:
                self._evidence_deadline = parse_utc(ed)
            except ValueError:
                pass
        phase = sess.get("phase")
        eid = sess.get("event_id")
        if phase == "WAITING":
            self.state = "WAITING"
            if not self._warmup_done and await asyncio.to_thread(self._warmup):
                self._schedule_retrain("warm-up bars extend beyond the training cutoff", None, None)
            return False
        if phase == "OPEN" and eid:
            existing = self.store.get_decision(sid, eid)
            if existing is None:
                await self._process_event(sess)
            else:
                self.last_event_id = eid
                self.state = "SUBMITTED"
                if existing.get("receipt") is None and existing["status"] in _RETRYABLE_DECISION_STATUSES:
                    await asyncio.to_thread(self._submit, sid, eid, existing["payload"], sess.get("deadline_utc"))
            return False
        if phase == "CLOSED":
            self.state = "CLOSED"
            if eid and eid not in self._closed_retry_done:
                existing = self.store.get_decision(sid, eid)
                if existing and existing.get("receipt") is None and \
                        existing["status"] in _RETRYABLE_DECISION_STATUSES:
                    self._closed_retry_done.add(eid)
                    # only an identical retry, which can recover the receipt of an accepted record
                    await asyncio.to_thread(self._submit, sid, eid, existing["payload"], None, 1)
            return False
        if phase == "FINISHED":
            await asyncio.to_thread(self._finish, sess)
            self.state = "FINISHED"
            return True
        return False

    def _warmup(self) -> bool:
        """Merge warm-up bars; True if they extend beyond the champion's cutoff enough to retrain."""
        res = self.client.get_bars(self.settings.bars_limit)
        if not (res.ok and isinstance(res.body, dict)):
            log.warning("warm-up bars failed: %s", res.error)
            return False
        if res.body.get("event_id") is not None:
            return False  # an event opened meanwhile: the OPEN path handles this snapshot
        self._warmup_done = True
        bars = res.body.get("bars")
        sid = self.settings.session_id
        self._archive(sid, "warmup", res.body)
        vr = validate_bars(bars if isinstance(bars, list) else [], None)
        n_fail = self._count_failures(vr)
        self._merge_snapshot(bars, vr)
        hist = self._history_copy()
        self._record("VALIDATE", "PASSED" if n_fail == 0 else "FAILED", details={
            "phase": "WAITING", "n_received": vr.n_received, "n_valid": vr.n_valid, "n_failures": n_fail,
            "issues": [asdict(i) for i in vr.issues[:50]], "history_last_date": hist["date"].iloc[-1]
            if len(hist) else None})
        tt = self.serving.trained_through if self.serving else None
        return _new_labels_since(hist, tt) >= policy.RETRAIN_MIN_NEW_LABELS

    def _count_failures(self, vr) -> int:
        n = sum(1 for i in vr.issues if i.rule not in _NON_FAILURE_RULES)
        if n:
            try:
                self.metrics.DATA_VALIDATION_FAILURES.inc(n)
            except Exception:  # noqa: BLE001
                pass
        return n

    def _merge_snapshot(self, bars: Any, vr) -> None:
        dates = {b.get("date") for b in (bars if isinstance(bars, list) else [])
                 if isinstance(b, dict) and isinstance(b.get("date"), str)}
        valid = vr.valid.copy()
        valid["date"] = valid["date"].astype(str)
        with self._history_lock:
            merged = merge_history(self._history, valid, dates)
            self._set_history(merged)

    def _archive(self, sid: str, name: str, body: dict) -> str:
        d = Path(self.settings.evidence_path) / "snapshots" / str(sid)
        d.mkdir(parents=True, exist_ok=True)
        text = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        path = d / f"{name}.json"
        if path.exists():
            if path.read_text(encoding="utf-8") == text:
                return str(path)
            path = d / f"{name}.refetch-{int(time.time() * 1000)}.json"  # never overwrite the original
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        return str(path)

    # ------------------------------------------------------------------ OPEN event
    async def _process_event(self, sess: dict) -> None:
        self._maybe_reload_serving()
        t0 = time.monotonic()
        res = await asyncio.to_thread(self._process_event_sync, sess, t0)
        if res and res.get("retrain"):
            r = res["retrain"]
            self._schedule_retrain(r["reason"], r["trigger"], r["event_id"])
        elif self.store.get("retrain_pending"):
            p = self.store.get("retrain_pending") or {}
            self._schedule_retrain(p.get("reason", "pending"), p.get("trigger"), sess.get("event_id"),
                                   resumed=True)

    def _fetch_bars(self, sess: dict, deadline: datetime | None) -> tuple[dict | None, bool]:
        """Returns (body, moved_on). moved_on=True: the session advanced, do not decide."""
        sid, eid, as_of = sess["session_id"], sess["event_id"], sess.get("as_of")
        attempt = 0
        while not self._stopping:
            attempt += 1
            res = self.client.get_bars(self.settings.bars_limit)
            body = res.body if res.ok and isinstance(res.body, dict) else None
            if body is not None:
                ident = (body.get("session_id"), body.get("event_id"), body.get("as_of"))
                if ident == (sid, eid, as_of):
                    return body, False
                self._record("FETCH", "MISMATCH_DISCARDED", event_id=eid, details={
                    "expected": {"session_id": sid, "event_id": eid, "as_of": as_of},
                    "received": {"session_id": ident[0], "event_id": ident[1], "as_of": ident[2]},
                    "attempt": attempt})
                s2 = self.client.get_session()
                if s2.ok and isinstance(s2.body, dict) and (
                        s2.body.get("event_id") != eid or s2.body.get("phase") != "OPEN"):
                    return None, True  # the event moved on; the main loop handles the new one
            else:
                log.warning("bars fetch failed (attempt %d): %s", attempt, res.error)
            wait = min(2.0, 0.2 * attempt)
            if res.retry_after:
                wait = min(5.0, max(wait, res.retry_after))
            if deadline is not None:
                remaining = (deadline - _now()).total_seconds() - FETCH_MARGIN_S
                if remaining <= 0:
                    break
                wait = min(wait, remaining)
            elif attempt >= 5:
                break
            time.sleep(wait)
        self._record("ERROR", "FETCH_FAILED", event_id=eid, details={"attempts": attempt,
                     "error": res.error if not self._stopping else "stopping"})
        return None, self._stopping

    def _process_event_sync(self, sess: dict, t0: float) -> dict | None:
        sid, eid = sess["session_id"], sess["event_id"]
        as_of, target = sess.get("as_of"), sess.get("next_session")
        self.state = "PROCESSING"
        self.last_event_id = eid
        deadline = None
        if sess.get("deadline_utc"):
            try:
                deadline = parse_utc(sess["deadline_utc"])
            except ValueError:
                deadline = None
        body, moved_on = self._fetch_bars(sess, deadline)
        if body is None and moved_on:
            self.state = "WAITING"
            return None
        if body is None:
            # justified abstention instead of a miss: no authoritative snapshot before the deadline
            out = {"payload": self._abstain_payload(sid, eid, as_of, target, "INVALID_DATA", None,
                                                    "bars unavailable before deadline")}
        else:
            bars = body.get("bars")
            snap = self._archive(sid, eid, body)
            data_sha = canonical_sha256(bars) if isinstance(bars, list) else None
            self._record("FETCH", "OK", event_id=eid, details={
                "n_bars": len(bars) if isinstance(bars, list) else None, "as_of": as_of,
                "data_sha256": data_sha, "snapshot": snap, "limit": self.settings.bars_limit})
            try:
                out = self._analyze_and_decide(sid, eid, as_of, target, bars if isinstance(bars, list) else [],
                                               data_sha, merge=True, settle=True)
            except Exception as exc:  # noqa: BLE001 - every event still gets exactly one decision
                log.exception("decision pipeline failed for %s", eid)
                err = f"{type(exc).__name__}: {exc}"[:500]
                self._record("ERROR", "DECISION_FAILED", event_id=eid, details={"error": err})
                code = "MODEL_UNAVAILABLE" if data_sha is not None else "INVALID_DATA"
                out = {"payload": self._abstain_payload(sid, eid, as_of, target, code, data_sha,
                                                        "decision pipeline error", error=err)}
        payload = self.store.save_pending(sid, eid, out["payload"])
        self._latest_payload = payload
        self._submit(sid, eid, payload, sess.get("deadline_utc"))
        try:
            self.metrics.PREDICTION_LATENCY.observe(time.monotonic() - t0)
        except Exception:  # noqa: BLE001
            pass
        self.state = "SUBMITTED"
        drift: DriftResult | None = out.get("drift")
        if drift is not None and drift.actionable:
            return {"retrain": {"reason": "drift: " + "; ".join(drift.reasons)[:300],
                                "trigger": out.get("drift_evidence_id"), "event_id": eid}}
        return None

    def _abstain_payload(self, sid: str, eid: str, as_of: str | None, target: str | None, code: str,
                         data_sha: str | None, why: str, **extra: Any) -> dict:
        s = self.serving
        ok = s is not None and s.trained_through and as_of and str(s.trained_through) <= as_of
        payload = {
            "schema_version": policy.SCHEMA_VERSION, "roll_no": self.settings.roll_no, "session_id": sid,
            "event_id": eid, "symbol": policy.SYMBOL, "as_of": as_of, "target_date": target,
            "status": "ABSTAINED", "direction": None, "probability_up": None,
            "model_version": s.version if ok else None, "model_sha256": s.sha256 if ok else None,
            "trained_through": str(s.trained_through) if ok else None,
            "data_sha256": data_sha, "drift_detected": bool(self.drift_detected), "reason_code": code,
        }
        self._record("ABSTAIN", code, event_id=eid, details={"reason": why, **extra})
        return payload

    def _settle(self, sid: str, hist: pd.DataFrame) -> None:
        closes = dict(zip(hist["date"].astype(str), hist["close"].astype(float), strict=False))
        for d in self.store.list_decisions(sid):
            p = d["payload"] or {}
            a, t = p.get("as_of"), p.get("target_date")
            if not a or not t or a not in closes or t not in closes:
                continue
            label = 1 if closes[t] > closes[a] else 0
            prob = p.get("probability_up") if p.get("status") == "PREDICTED" else None
            brier = (float(prob) - label) ** 2 if prob is not None else None
            self.store.add_settled(sid, d["event_id"], a, t, prob, label, brier)

    def _live_metrics(self, sid: str, hist: pd.DataFrame) -> dict:
        settled = self.store.list_settled(sid)
        pred = [s for s in settled if s.get("probability_up") is not None]
        out: dict = {"n_settled": len(settled), "n_predicted": len(pred),
                     "coverage": (len(pred) / len(settled)) if settled else None}
        if pred:
            ys = [int(s["label"]) for s in pred]
            ps = [float(s["probability_up"]) for s in pred]
            bl = [baseline_prob_at(hist, str(s["as_of"])) for s in pred]
            out["brier"] = sum((p - y) ** 2 for p, y in zip(ps, ys, strict=True)) / len(ys)
            out["accuracy"] = sum(int((p > 0.5) == bool(y)) for p, y in zip(ps, ys, strict=True)) / len(ys)
            pos = [p > 0.5 for p, y in zip(ps, ys, strict=True) if y == 1]
            neg = [p <= 0.5 for p, y in zip(ps, ys, strict=True) if y == 0]
            rates = [sum(x) / len(x) for x in (pos, neg) if x]
            out["balanced_accuracy"] = sum(rates) / len(rates) if rates else None
            pairs = [(b, y) for b, y in zip(bl, ys, strict=True) if b is not None]
            out["baseline_brier"] = sum((b - y) ** 2 for b, y in pairs) / len(pairs) if pairs else None
            try:
                self.metrics.ROLLING_BRIER.labels(model="model").set(out["brier"])
                if out["baseline_brier"] is not None:
                    self.metrics.ROLLING_BRIER.labels(model="baseline").set(out["baseline_brier"])
            except Exception:  # noqa: BLE001
                pass
        return out

    def _drift_state(self, sid: str) -> dict:
        return self.store.get(f"drift:{sid}") or {"shrink_active": False, "last_alert_event_index": None}

    def _analyze_and_decide(self, sid: str, eid: str, as_of: str | None, target: str | None,
                            bars: list, data_sha: str | None, *, merge: bool, settle: bool) -> dict:
        vr = validate_bars(bars, as_of)
        n_fail = self._count_failures(vr)
        self._note_quality(sid, eid, bad=(n_fail > 0 or not vr.latest_valid))
        self._record("VALIDATE", "PASSED" if n_fail == 0 and vr.latest_valid else "FAILED", event_id=eid,
                     details={"n_received": vr.n_received, "n_valid": vr.n_valid, "n_failures": n_fail,
                              "latest_valid": vr.latest_valid, "as_of": as_of,
                              "issues": [asdict(i) for i in vr.issues[:50]]})
        if merge:
            self._merge_snapshot(bars, vr)
        hist = self._history_copy()
        live = {}
        if settle:
            try:
                self._settle(sid, hist)
                live = self._live_metrics(sid, hist)
            except Exception as exc:  # noqa: BLE001
                log.warning("settlement failed: %s", exc)
        hist_upto = hist[hist["date"] <= as_of] if as_of else hist

        # ---- DRIFT_CHECK
        serving = self.serving
        ds = self._drift_state(sid)
        event_index = len(self.store.list_decisions(sid)) + 1
        drift: DriftResult | None = None
        drift_eid = None
        try:
            drift = check_drift(hist_upto, serving.trained_through if serving else None,
                                self.store.list_settled(sid), ds.get("last_alert_event_index"), event_index)
            if drift.actionable:
                ds["last_alert_event_index"] = event_index
                ds["shrink_active"] = True
            elif not drift.detected:
                ds["last_alert_event_index"] = None
                ds["shrink_active"] = False
            self.store.set(f"drift:{sid}", ds)
            self.drift_detected = drift.detected
            all_insufficient = all(v.get("insufficient") for v in drift.statistics.values())
            outcome = "DETECTED" if drift.detected else ("INSUFFICIENT_DATA" if all_insufficient else "NOT_DETECTED")
            drift_eid = self._record("DRIFT_CHECK", outcome, event_id=eid, details={
                "statistic": {k: v.get("value") for k, v in drift.statistics.items()},
                "threshold": drift.thresholds, "window": drift.window, "detected": drift.detected,
                "actionable": drift.actionable, "reasons": drift.reasons, "statistics": drift.statistics,
                "shrink_active": ds["shrink_active"], "live_metrics": live,
                "data_quality": self._quality_report(hist, sid)})
            try:
                self.metrics.DRIFT_DETECTED.set(1 if drift.detected else 0)
                for k, v in drift.statistics.items():
                    if v.get("value") is not None:
                        self.metrics.DRIFT_STATISTIC.labels(name=k).set(float(v["value"]))
            except Exception:  # noqa: BLE001
                pass
        except Exception as exc:  # noqa: BLE001
            self._record("ERROR", "DRIFT_CHECK_FAILED", event_id=eid, details={"error": str(exc)[:300]})
            self.drift_detected = False

        payload = self._decide(sid, eid, as_of, target, vr, data_sha, hist_upto,
                               bool(self.drift_detected), bool(ds.get("shrink_active")))
        return {"payload": payload, "drift": drift, "drift_evidence_id": drift_eid}

    def _model_for(self, as_of: str, hist_upto: pd.DataFrame) -> ServingModel | None:
        with self._serving_lock:
            s = self.serving
        if s is not None and (s.trained_through is None or str(s.trained_through) <= as_of):
            return s
        # serving model saw data after as_of (should not happen): previous, then baseline
        cur = self.registry.current() or {}
        prev = cur.get("previous")
        if prev:
            try:
                p = self.registry.load_version(prev, "previous")
                if p.trained_through and str(p.trained_through) <= as_of:
                    return p
            except Exception:  # noqa: BLE001
                pass
        try:
            return self.registry.build_baseline_fallback(hist_upto)
        except Exception:  # noqa: BLE001
            return None

    def _decide(self, sid: str, eid: str, as_of: str | None, target: str | None, vr, data_sha: str | None,
                hist_upto: pd.DataFrame, drift_detected: bool, shrink_active: bool) -> dict:
        serving = self.serving
        tt_ok = serving is not None and serving.trained_through and as_of and str(serving.trained_through) <= as_of
        base = {
            "schema_version": policy.SCHEMA_VERSION, "roll_no": self.settings.roll_no, "session_id": sid,
            "event_id": eid, "symbol": policy.SYMBOL, "as_of": as_of, "target_date": target,
            "status": "ABSTAINED", "direction": None, "probability_up": None,
            "model_version": serving.version if tt_ok else None,
            "model_sha256": serving.sha256 if tt_ok else None,
            "trained_through": str(serving.trained_through) if tt_ok else None,
            "data_sha256": data_sha, "drift_detected": bool(drift_detected), "reason_code": None,
        }

        def abstain(code: str, why: str, **extra) -> dict:
            p = {**base, "reason_code": code}
            if code == "INVALID_DATA" and data_sha is None:
                p["data_sha256"] = None
            self._record("ABSTAIN", code, event_id=eid, details={"reason": why, **extra})
            return p

        if data_sha is None:
            return abstain("INVALID_DATA", "snapshot could not be canonically serialized")
        if not vr.latest_valid:
            return abstain("INVALID_DATA", "as_of bar missing or failed validation",
                           issues=[asdict(i) for i in vr.issues if i.date == as_of][:20])
        if not target:
            log.warning("no next_session supplied; target_date null")
        if len(hist_upto) < policy.MIN_FEATURE_HISTORY or hist_upto["date"].iloc[-1] != as_of:
            return abstain("INSUFFICIENT_DATA", "not enough valid history for features",
                           n_valid_history=int(len(hist_upto)))
        X = latest_features(hist_upto)
        if X is None:
            return abstain("INSUFFICIENT_DATA", "features incomplete for as_of",
                           n_valid_history=int(len(hist_upto)))
        p_base = baseline_prob_at(hist_upto, as_of)
        model = self._model_for(as_of, hist_upto)
        p_model = None
        err = None
        if model is not None:
            try:
                cols = model.feature_columns
                p_model = predict_proba_up(model.model, X[cols] if cols else X)
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"[:300]
                model = None
        if model is None:
            try:
                model = self.registry.build_baseline_fallback(hist_upto)
                p_model = predict_proba_up(model.model, X)
            except Exception as exc:  # noqa: BLE001
                return abstain("MODEL_UNAVAILABLE", "no model could produce a probability",
                               error=str(exc)[:300], model_error=err)
        w, drift_shrink = blend_weight(model.kind, p_base, shrink_active)
        p = (1 - w) * p_model + w * (p_base if p_base is not None else 0.0)
        p = round(min(max(p, policy.PROB_CLIP[0]), policy.PROB_CLIP[1]), 6)
        if not math.isfinite(p):
            return abstain("MODEL_UNAVAILABLE", "non-finite probability")
        mtt = str(model.trained_through) if model.trained_through else str(hist_upto["date"].iloc[-1])
        payload = {**base, "status": "PREDICTED", "direction": "UP" if p > 0.5 else "DOWN",
                   "probability_up": p, "model_version": model.version, "model_sha256": model.sha256,
                   "trained_through": mtt, "reason_code": "OK"}
        self._record("PREDICT", "PREDICTED", event_id=eid, model_version=model.version, details={
            "p_model": p_model, "p_baseline": p_base, "blend_weight": w,
            "drift_shrink_applied": drift_shrink, "p_final": p,
            "model_kind": model.kind, "model_sha256": model.sha256, "trained_through": mtt,
            "model_error": err, "features": {k: float(v) for k, v in X.iloc[0].items()}})
        return payload

    def _submit(self, sid: str, eid: str, payload: dict, deadline_utc: str | None,
                max_attempts: int | None = None) -> Result | None:
        deadline = None
        if deadline_utc:
            try:
                deadline = parse_utc(deadline_utc)
            except ValueError:
                deadline = None
        if deadline is None and max_attempts is None:
            max_attempts = 3
        before = self.store.get_decision(sid, eid)
        key = f"attempts:{sid}:{eid}"

        def on_attempt(n: int, r: Result) -> None:
            # attempt_no keeps increasing across polls/restarts for the same event
            self.store.set(key, int(self.store.get(key, 0) or 0) + 1)
            self.plog.record(sid, eid, int(self.store.get(key)), payload, r)

        res = send_with_retry(lambda: self.client.post_prediction(payload), deadline, on_attempt,
                              max_attempts=max_attempts)
        if res.ok:
            receipt = res.body or {}
            self.store.attach_receipt(sid, eid, receipt, "ACCEPTED")
            self.last_receipt_id = receipt.get("receipt_id")
            if not (before and before.get("receipt")):
                try:
                    self.metrics.record_prediction(payload["status"])
                except Exception:  # noqa: BLE001
                    pass
            self._record("SUBMIT", "ACCEPTED", event_id=eid, model_version=payload.get("model_version"),
                         details={"http_status": res.http_status, "receipt_id": receipt.get("receipt_id"),
                                  "status": payload["status"], "reason_code": payload["reason_code"]})
        else:
            try:
                self.metrics.SUBMISSION_FAILURES.inc()
            except Exception:  # noqa: BLE001
                pass
            if res.http_status == 409:
                status = "CONFLICT"
            elif res.http_status in (400, 401, 403, 413, 422):
                status = "REJECTED"
            else:
                status = "FAILED"
            self.store.attach_receipt(sid, eid, None, status)
            self._record("ERROR", f"SUBMIT_{status}", event_id=eid, model_version=payload.get("model_version"),
                         details={"http_status": res.http_status, "error": res.error})
        return res

    # ------------------------------------------------------------------ FINISHED
    def _finish(self, sess: dict) -> None:
        sid = sess["session_id"]
        attempt = 0
        while True:
            attempt += 1
            res = self.client.get_bars(self.settings.bars_limit)
            if (res.ok and isinstance(res.body, dict)) or self._stopping:
                break
            wait = min(10.0, 0.5 * 2 ** min(attempt, 5))
            if res.retry_after:
                wait = max(wait, min(res.retry_after, 30.0))
            dl = self._evidence_deadline
            if dl is None:
                if attempt >= 5:
                    break
            elif (dl - _now()).total_seconds() <= wait:
                break
            time.sleep(wait)
        if res.ok and isinstance(res.body, dict):
            bars = res.body.get("bars") if isinstance(res.body.get("bars"), list) else []
            self._archive(sid, "final", res.body)
            vr = validate_bars(bars, res.body.get("as_of") or sess.get("as_of"))
            n_fail = self._count_failures(vr)
            self._merge_snapshot(bars, vr)
            hist = self._history_copy()
            self._settle(sid, hist)
            live = self._live_metrics(sid, hist)
            self._record("VALIDATE", "PASSED" if n_fail == 0 else "FAILED", details={
                "phase": "FINISHED", "n_received": vr.n_received, "n_valid": vr.n_valid,
                "n_failures": n_fail, "live_metrics": live})
        else:
            self._record("ERROR", "FINAL_FETCH_FAILED", details={"error": res.error})

    # ------------------------------------------------------------------ retraining
    # ---- data quality -------------------------------------------------------
    def _current_sid(self) -> str:
        return str(self.store.get("dq_session") or "")

    def _note_quality(self, sid: str, eid: str, *, bad: bool) -> None:
        """Rolling record of whether recent event snapshots failed validation."""
        try:
            key = f"dq_recent:{sid}"
            seen = [x for x in (self.store.get(key) or []) if x.get("event_id") != eid]
            seen.append({"event_id": eid, "bad": bool(bad)})
            seen = seen[-policy.DQ_RECENT_EVENTS:]
            self.store.set(key, seen)
            self.store.set("dq_session", sid)
            ratio = sum(1 for x in seen if x["bad"]) / len(seen)
            self.metrics.DATA_QUALITY_INVALID_RATIO.set(ratio)
        except Exception:  # noqa: BLE001
            pass

    def _quality_report(self, hist: pd.DataFrame, sid: str | None) -> dict:
        return training_quality(hist, self.store.get(f"dq_recent:{sid}") if sid is not None else None)

    def _schedule_retrain(self, reason: str, trigger: str | None, event_id: str | None,
                          resumed: bool = False) -> None:
        hist = self._history_copy()
        tt = self.serving.trained_through if self.serving else None
        n_lab = _labeled_rows(hist)
        n_new = _new_labels_since(hist, tt)
        counts = {"labeled_rows": n_lab, "min_train_rows": policy.MIN_TRAIN_ROWS, "new_labels": n_new,
                  "min_new_labels": policy.RETRAIN_MIN_NEW_LABELS, "incumbent_trained_through": tt,
                  "trigger_evidence_id": trigger, "reason": reason, "resumed": resumed}
        was_pending = bool(self.store.get("retrain_pending"))
        if self._retrain_task is not None and not self._retrain_task.done():
            self.store.set("retrain_pending", {"reason": reason, "trigger": trigger, "since": utc_now_iso()})
            if not resumed:
                self._record("RETRAIN_REQUESTED", "QUEUED", event_id=event_id,
                             details={**counts, "note": "a retrain is already running; queued"})
            return
        if n_lab < policy.MIN_TRAIN_ROWS or n_new < policy.RETRAIN_MIN_NEW_LABELS:
            self.store.set("retrain_pending", {"reason": reason, "trigger": trigger, "since": utc_now_iso()})
            self._record("RETRAIN_REQUESTED", "BLOCKED", event_id=event_id,
                         details={**counts, "note": "insufficient safe labeled data; will resume automatically"})
            if not was_pending:
                try:
                    self.metrics.record_retrain("blocked")
                except Exception:  # noqa: BLE001
                    pass
            return
        dq = self._quality_report(hist, self._current_sid())
        counts["training_data_quality"] = dq
        if not dq["ok"]:
            self.store.set("retrain_pending", {"reason": reason, "trigger": trigger, "since": utc_now_iso()})
            self._record("RETRAIN_REQUESTED", "BLOCKED_DATA_QUALITY", event_id=event_id,
                         details={**counts, "note": "training data failed quality checks; "
                                  "retrain deferred and resumed automatically once quality recovers"})
            if not was_pending:
                try:
                    self.metrics.record_retrain("blocked")
                except Exception:  # noqa: BLE001
                    pass
            return
        self.store.set("retrain_pending", None)
        self._record("RETRAIN_REQUESTED", "STARTED", event_id=event_id, details=counts)
        self._retrain_task = asyncio.get_running_loop().create_task(
            self._retrain(hist, reason, trigger, event_id), name="nvda-retrain")

    async def _run_training(self, hist: pd.DataFrame, reason: str):
        args = (hist, Path(self.settings.models_dir), reason, self._data_version(hist))
        if self._use_process:
            try:
                if self._pool is None:
                    self._pool = concurrent.futures.ProcessPoolExecutor(
                        max_workers=1, mp_context=multiprocessing.get_context("spawn"))
                return await asyncio.get_running_loop().run_in_executor(self._pool, train_candidate, *args)
            except concurrent.futures.process.BrokenProcessPool:
                log.warning("training process pool broken; falling back to a thread")
                self._pool = None
        return await asyncio.to_thread(train_candidate, *args)

    async def _retrain(self, hist: pd.DataFrame, reason: str, trigger: str | None, event_id: str | None) -> None:
        old = self.serving
        try:
            cand = await self._run_training(hist, reason)
        except InsufficientDataError as exc:
            self.store.set("retrain_pending", {"reason": reason, "trigger": trigger, "since": utc_now_iso()})
            self._record("TRAIN", "BLOCKED", event_id=event_id, details={"error": str(exc),
                         "trigger_evidence_id": trigger})
            self.metrics.record_retrain("blocked")
            return
        except Exception as exc:  # noqa: BLE001
            self._record("ERROR", "TRAIN_FAILED", event_id=event_id, details={
                "error": f"{type(exc).__name__}: {exc}"[:500], "trigger_evidence_id": trigger})
            self.metrics.record_retrain("failed")
            return
        self._record("TRAIN", "SUCCEEDED", event_id=event_id, model_version=cand.version,
                     details=self._train_details(cand, reason, trigger))
        try:
            gate = await asyncio.to_thread(quality_gate, cand, old, hist)
        except Exception as exc:  # noqa: BLE001
            self._record("ERROR", "QUALITY_CHECK_FAILED", event_id=event_id, details={"error": str(exc)[:500]})
            self.metrics.record_retrain("failed")
            return
        self._record("QUALITY_CHECK", "PASSED" if gate.passed else "FAILED", event_id=event_id,
                     model_version=cand.version, details={**gate.to_dict(), "trigger_evidence_id": trigger,
                                                          "candidate_version": cand.version,
                                                          "incumbent_version": old.version if old else None})
        if not gate.passed:
            self._record("REJECT", "REJECTED", event_id=event_id, details={
                "candidate_version": cand.version, "candidate_sha256": cand.model_sha256,
                "incumbent_version": old.version if old else None, "reasons": gate.reasons,
                "serving_version": self.serving.version if self.serving else None,
                "trigger_evidence_id": trigger})
            self.metrics.record_retrain("rejected")
            return
        try:
            def _promote() -> ServingModel:
                self.registry.promote(cand, reason=f"quality gate passed ({reason})"[:200])
                return self.registry.load_serving(hist)
            new = await asyncio.to_thread(_promote)
            if new.sha256 != cand.model_sha256 or new.version != cand.version:
                raise PromotionError(f"reloaded {new.version}/{new.sha256[:12]} != candidate")
        except Exception as exc:  # noqa: BLE001
            self._record("ERROR", "PROMOTION_FAILED", event_id=event_id, details={"error": str(exc)[:500]})
            self.metrics.record_retrain("failed")
            return
        self._set_serving(new)
        sid = self.settings.session_id
        if sid:
            ds = self._drift_state(sid)
            ds["shrink_active"] = False
            self.store.set(f"drift:{sid}", ds)
        self._record("PROMOTE", "PROMOTED", event_id=event_id, model_version=new.version, details={
            "old_version": old.version if old else None, "old_sha256": old.sha256 if old else None,
            "new_version": new.version, "new_sha256": new.sha256, "serving_version": self.serving.version,
            "serving_sha256": self.serving.sha256, "serving_verified": self.serving.sha256 == cand.model_sha256,
            "trained_through": new.trained_through, "mlflow_run_id": cand.mlflow_run_id,
            "trigger_evidence_id": trigger})
        self.metrics.record_retrain("promoted")

    # ------------------------------------------------------------------ offline
    def _offline_predict(self) -> None:
        raw = load_dataset(self.settings.dataset_path).tail(self.settings.bars_limit)
        bars = frame_to_bars(raw)
        if not bars:
            raise RuntimeError("dataset is empty")
        as_of = str(bars[-1]["date"])
        sid, eid = "offline", f"offline-{as_of}"
        existing = self.store.get_decision(sid, eid)
        if existing is not None:
            self._latest_payload = existing["payload"]
            self.last_event_id = eid
            return
        data_sha = canonical_sha256(bars)
        self.last_event_id = eid
        self._record("FETCH", "OK_LOCAL_CSV", event_id=eid, session_id=sid, details={
            "n_bars": len(bars), "as_of": as_of, "data_sha256": data_sha,
            "source": str(self.settings.dataset_path)})
        # history already holds the CSV; target_date unknown offline (never computed)
        out = self._analyze_and_decide(sid, eid, as_of, None, bars, data_sha, merge=False, settle=False)
        payload = self.store.save_pending(sid, eid, out["payload"])
        self.store.attach_receipt(sid, eid, None, "LOCAL_ONLY")
        self.plog.record(sid, eid, 0, payload, Result(None, None, "offline: not submitted"))
        self._latest_payload = payload


def build_agent(settings: Settings) -> Agent:
    return Agent.from_settings(settings)


# ---------------------------------------------------------------------- CLI: make train
def train_now(settings: Settings, reason: str = "manual") -> int:
    """Train on the currently visible history (state store; dev CSV if empty), gate, promote."""
    agent = Agent(settings)
    agent._open_local()
    hist = agent.store.load_history()
    source = "state-store"
    try:
        csv = _valid_history(load_dataset(settings.dataset_path))
    except Exception:  # noqa: BLE001
        csv = _empty_history()
    if len(hist):
        hist["date"] = hist["date"].astype(str)
        hist = merge_history(csv, hist, set(hist["date"])) if len(csv) else hist
    else:
        hist, source = csv, "dataset"
    hist = _valid_history(hist)
    try:
        old = agent.registry.load_serving(hist) if (agent.registry.current() or {}).get("champion") else None
    except Exception:  # noqa: BLE001
        old = None
    try:
        cand = train_candidate(hist, settings.models_dir, reason, Agent._data_version(hist))
    except InsufficientDataError as exc:
        agent._record("TRAIN", "BLOCKED", details={"reason": reason, "error": str(exc)}, model_version=None)
        print(f"[train] BLOCKED: {exc}")
        metrics_mod.record_retrain("blocked")
        return 2
    agent.serving = old
    agent._record("TRAIN", "SUCCEEDED", model_version=cand.version,
                  details={**Agent._train_details(cand, reason, None), "history_source": source})
    gate = quality_gate(cand, old if old and old.kind != "baseline-fallback" else None, hist)
    agent._record("QUALITY_CHECK", "PASSED" if gate.passed else "FAILED", model_version=cand.version,
                  details=gate.to_dict())
    print(json.dumps({"candidate": cand.version, "trained_through": cand.trained_through,
                      "history_source": source, "n_history": len(hist), "gate_passed": gate.passed,
                      "reasons": gate.reasons}, indent=2))
    if not gate.passed:
        agent._record("REJECT", "REJECTED", details={"candidate_version": cand.version, "reasons": gate.reasons,
                      "incumbent_version": old.version if old else None})
        return 1
    new = agent.registry.promote(cand, reason=f"make train ({reason})")
    agent._record("PROMOTE", "PROMOTED", model_version=new.version, details={
        "old_version": old.version if old else None, "old_sha256": old.sha256 if old else None,
        "new_version": new.version, "new_sha256": new.sha256, "serving_verified": new.sha256 == cand.model_sha256})
    print(f"[train] promoted {new.version}; a running agent reloads it before its next event")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nvda.agent")
    sub = ap.add_subparsers(dest="cmd")
    t = sub.add_parser("train", help="train on currently visible data, gate, promote on pass")
    t.add_argument("--reason", default="manual")
    sub.add_parser("run", help="run the agent loop without the HTTP API")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    if a.cmd == "train":
        return train_now(settings, a.reason)
    if a.cmd == "run":
        agent = build_agent(settings)
        try:
            asyncio.run(agent.run())
        except KeyboardInterrupt:
            pass
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def training_quality(hist: pd.DataFrame, recent_events: list | None) -> dict:
    """Data-quality checks on the data a retrain would learn from (pure, testable).

    Blocking rule: share of recent event snapshots that failed validation
    (> DQ_MAX_INVALID_RATIO -> ok False -> retrain BLOCKED_DATA_QUALITY, resumed later).
    Large moves and missing-session gaps are reported as warnings, never blockers.
    """
    reasons: list[str] = []
    recent = list(recent_events or [])
    n_ev = len(recent)
    ratio = (sum(1 for x in recent if x.get("bad")) / n_ev) if n_ev else 0.0
    if n_ev and ratio > policy.DQ_MAX_INVALID_RATIO:
        reasons.append(f"recent invalid ratio {ratio:.2f} > {policy.DQ_MAX_INVALID_RATIO}")
    tail = hist.tail(policy.DQ_RECENT_ROWS)
    n_extreme, n_gaps = 0, 0
    if len(tail) >= 2:
        c = tail["close"].astype(float).to_numpy()
        lr = np.diff(np.log(c))
        n_extreme = int(np.sum(np.abs(lr) > policy.DQ_MAX_ABS_LOG_RETURN))
        d = pd.to_datetime(tail["date"].astype(str)).to_numpy()
        gaps = np.diff(d).astype("timedelta64[D]").astype(int)
        n_gaps = int(np.sum(gaps > policy.DQ_MAX_GAP_DAYS))
    # Large moves and gaps are WARNINGS only: an injected price/volatility shift is exactly
    # the drift we must retrain on, so it must never block retraining. Only malformed
    # (invalid) snapshots - unambiguous data-quality failures - block a retrain.
    warnings: list[str] = []
    if n_extreme > 0:
        warnings.append(f"{n_extreme} large move(s) with |log return| > {policy.DQ_MAX_ABS_LOG_RETURN}")
    if n_gaps > policy.DQ_MAX_GAPS:
        warnings.append(f"{n_gaps} gaps > {policy.DQ_MAX_GAP_DAYS} days in last {policy.DQ_RECENT_ROWS} rows")
    return {"ok": not reasons, "reasons": reasons, "warnings": warnings, "recent_events": n_ev,
            "recent_invalid_ratio": round(ratio, 4), "extreme_returns": n_extreme, "gaps": n_gaps,
            "rows_inspected": int(len(tail)),
            "thresholds": {"max_invalid_ratio": policy.DQ_MAX_INVALID_RATIO,
                           "max_abs_log_return": policy.DQ_MAX_ABS_LOG_RETURN,
                           "max_gap_days": policy.DQ_MAX_GAP_DAYS, "max_gaps": policy.DQ_MAX_GAPS,
                           "rows": policy.DQ_RECENT_ROWS}}
