"""Student-hosted REST API (port 8000): health, readiness, latest prediction,
Prometheus metrics and agent status. The agent loop runs in the same process
as an asyncio task started from the lifespan.

Entrypoint: ``uvicorn nvda.api:app --host 0.0.0.0 --port 8000``
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from nvda import metrics
from nvda.config import ConfigError, Settings, load_settings

log = logging.getLogger(__name__)

STATUS_KEYS = ("roll_no", "last_event_id", "state", "last_action", "model_version", "drift_detected",
               "last_receipt_id")
_SECRET_KEYS = {"token", "market_api_token", "authorization", "bearer", "slack_webhook_url"}
_NOT_READY_STATES = {"STARTING", "CONFIG_ERROR", "ERROR"}


def _scrub(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items() if str(k).lower() not in _SECRET_KEYS}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return obj


def _maybe_call(x: Any) -> Any:
    return x() if callable(x) else x


def _build_agent(settings: Settings) -> Any:
    """Lazily construct the step-4 agent. Raises if unavailable."""
    import nvda.agent as agent_mod

    if hasattr(agent_mod, "build_agent"):
        return agent_mod.build_agent(settings)
    Agent = agent_mod.Agent
    if hasattr(Agent, "from_settings"):
        return Agent.from_settings(settings)
    from nvda.registry import ModelRegistry

    registry = ModelRegistry(settings.models_dir, settings.mlflow_tracking_uri)
    return Agent(settings, registry, None, None, metrics)


def create_app(settings: Settings | None = None, agent: Any = None, start_agent: bool = True) -> FastAPI:
    state: dict[str, Any] = {"settings": settings, "agent": agent, "config_error": None,
                             "agent_error": None, "task": None}

    def _load_settings() -> None:
        if state["settings"] is None:
            try:
                state["settings"] = load_settings()
            except ConfigError as exc:
                state["config_error"] = str(exc)
                log.error("CONFIG_ERROR: %s", exc)
                return
        s = state["settings"]
        if s is not None and s.is_replay:
            try:
                s.validate_replay()
            except ConfigError as exc:
                state["config_error"] = str(exc)
                log.error("CONFIG_ERROR: %s", exc)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _load_settings()
        if state["agent"] is None and start_agent and state["settings"] is not None:
            try:
                state["agent"] = _build_agent(state["settings"])
            except Exception as exc:  # agent module not ready / construction failed
                state["agent_error"] = f"{type(exc).__name__}: {exc}"
                log.exception("agent unavailable; running degraded (health only)")
        ag = state["agent"]
        if ag is not None and start_agent and hasattr(ag, "run"):
            async def _runner():
                try:
                    await ag.run()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    state["agent_error"] = f"{type(exc).__name__}: {exc}"
                    log.exception("agent task crashed")
            state["task"] = asyncio.create_task(_runner(), name="nvda-agent")
        try:
            yield
        finally:
            task = state["task"]
            if task is not None and not task.done():
                stop = getattr(state["agent"], "stop", None)
                if callable(stop):
                    with contextlib.suppress(Exception):
                        res = stop()
                        if asyncio.iscoroutine(res):
                            await asyncio.wait_for(res, timeout=5)
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task

    app = FastAPI(title="NVDA market intelligence", version="1.0", lifespan=lifespan)
    app.state.nvda = state

    def _roll_no() -> str | None:
        s = state["settings"]
        return s.roll_no if s is not None else None

    def _status() -> dict:
        ag = state["agent"]
        st: dict = {}
        if ag is not None:
            try:
                st = dict(ag.status())
            except Exception as exc:
                st = {"state": "ERROR", "error": str(exc)}
        out = {k: st.get(k) for k in STATUS_KEYS}
        out["roll_no"] = out["roll_no"] or _roll_no()
        if out["drift_detected"] is None:
            out["drift_detected"] = False
        if state["config_error"]:
            out["state"] = "CONFIG_ERROR"
        elif out["state"] is None:
            out["state"] = "DEGRADED" if ag is None else "STARTING"
        extra = {k: v for k, v in st.items() if k not in STATUS_KEYS}
        if state["agent_error"]:
            extra["agent_error"] = state["agent_error"]
        if state["config_error"]:
            extra["config_error"] = state["config_error"]
        out.update(_scrub(extra))
        return out

    def _ready() -> tuple[bool, str | None]:
        if state["config_error"] or state["agent"] is None:
            return False, None
        st = _status()
        mv = st.get("model_version")
        is_ready = getattr(state["agent"], "is_ready", None)
        if callable(is_ready):
            try:
                ok = bool(is_ready())
            except Exception:
                ok = False
        else:
            ok = mv is not None and st.get("state") not in _NOT_READY_STATES
        return ok, mv

    @app.get("/health")
    def health():
        return {"status": "ok", "roll_no": _roll_no()}

    @app.get("/ready")
    def ready():
        ok, mv = _ready()
        metrics.SERVICE_READY.set(1 if ok else 0)
        body = {"ready": ok, "model_version": mv}
        if state["config_error"]:
            body["reason"] = "CONFIG_ERROR"
        return JSONResponse(body, status_code=200 if ok else 503)

    def _latest_payload() -> dict | None:
        ag = state["agent"]
        if ag is not None:
            try:
                p = _maybe_call(getattr(ag, "latest_payload", None))
                if p:
                    return p
            except Exception:
                log.exception("agent.latest_payload failed")
        s = state["settings"]
        if s is None:
            return None
        path = s.evidence_path / "predictions.jsonl"
        try:
            with open(path, "rb") as f:
                lines = [ln for ln in f.read().splitlines() if ln.strip()]
            if lines:
                rec = json.loads(lines[-1])
                return rec.get("payload", rec) if isinstance(rec, dict) else None
        except (OSError, ValueError):
            pass
        return None

    @app.get("/prediction/latest")
    def prediction_latest():
        p = _latest_payload()
        if not p:
            return JSONResponse({"error_code": "NO_PREDICTION", "message": "no prediction attempted yet"},
                                status_code=404)
        return _scrub(p)

    @app.get("/metrics")
    def prom_metrics():
        ok, _ = _ready()
        metrics.SERVICE_READY.set(1 if ok else 0)
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def agent_status():
        return _status()

    return app


app = create_app()
