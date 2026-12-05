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

import hmac
import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from nvda import control, metrics
from nvda.control_page import PAGE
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
                             "agent_error": None, "task": None,
                             "base_settings": None, "lock": asyncio.Lock()}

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

    def _launch(settings_: Settings) -> None:
        """Build an agent for ``settings_`` and run it as a background task."""
        state["settings"], state["config_error"], state["agent_error"] = settings_, None, None
        if settings_.is_replay:
            try:
                settings_.validate_replay()
            except ConfigError as exc:
                state["config_error"] = str(exc)
        try:
            state["agent"] = _build_agent(settings_)
        except Exception as exc:  # agent module not ready / construction failed
            state["agent"] = None
            state["agent_error"] = f"{type(exc).__name__}: {exc}"
            log.exception("agent unavailable; running degraded (health only)")
            return
        _run_task()

    def _run_task() -> None:
        ag = state["agent"]
        if ag is None or not hasattr(ag, "run"):
            return

        async def _runner():
            try:
                await ag.run()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                state["agent_error"] = f"{type(exc).__name__}: {exc}"
                log.exception("agent task crashed")
        state["task"] = asyncio.create_task(_runner(), name="nvda-agent")

    async def _halt() -> None:
        task = state["task"]
        if task is not None and not task.done():
            stop = getattr(state["agent"], "stop", None)
            if callable(stop):
                with contextlib.suppress(Exception):
                    res = stop()
                    if asyncio.iscoroutine(res):
                        await asyncio.wait_for(res, timeout=5)
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(asyncio.shield(task), timeout=10)
            if not task.done():
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task
        store = getattr(state["agent"], "store", None)
        if store is not None and hasattr(store, "close"):
            with contextlib.suppress(Exception):
                await asyncio.to_thread(store.close)
        state["task"] = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _load_settings()
        s = state["settings"]
        if s is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(control.ensure_dataset, s)
            state["base_settings"] = control.offline_settings(s)
            if not s.is_replay and start_agent and state["agent"] is None:
                resumed = control.load_runtime(s)  # demo connection survives restarts
                if resumed is not None:
                    log.info("resuming persisted demo connection (session %s)", resumed.session_id)
                    state["settings"] = s = resumed
                    state["config_error"] = None
        if state["agent"] is None and start_agent and s is not None:
            _launch(s)
        elif start_agent:
            _run_task()
        try:
            yield
        finally:
            await _halt()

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

    # ------------------------------------------------------------ hosted demo control
    def _check_key(request: Request) -> None:
        key = os.environ.get("CONTROL_KEY")
        if key and not hmac.compare_digest(request.headers.get("x-control-key", ""), key):
            raise HTTPException(403, "control key required")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return HTMLResponse(PAGE)

    @app.get("/control/info")
    def control_info():
        s = state["settings"]
        live = getattr(state["agent"], "settings", None)  # the agent may have adopted a session
        if s is not None and live is not None and getattr(live, "data_mode", None) == s.data_mode:
            s = live
        return {"roll_no": _roll_no(), "mode": s.data_mode if s else None,
                "session_id": s.session_id if s and s.is_replay else None,
                "market_api_host": (control.urlparse(s.market_api_url).netloc
                                    if s and s.is_replay and s.market_api_url else None),
                "running": bool(state["task"] is not None and not state["task"].done()),
                "control_key_required": bool(os.environ.get("CONTROL_KEY"))}

    @app.get("/control/events")
    def control_events(n: int = 25):
        s = state["settings"]
        return {"events": _scrub(control.tail_events(s, max(1, min(n, 200)))) if s else []}

    @app.post("/control/start")
    async def control_start(request: Request):
        _check_key(request)
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "JSON body required")
        if not isinstance(body, dict):
            raise HTTPException(400, "JSON object required")
        base = state["base_settings"] or state["settings"]
        if base is None:
            raise HTTPException(503, state["config_error"] or "service not configured")
        try:
            url, token, sid = control.validate_connection(
                body.get("market_api_url"), body.get("market_api_token"), body.get("session_id"))
        except control.ControlError as exc:
            raise HTTPException(exc.status, str(exc))
        async with state["lock"]:
            cur = state["settings"]
            if cur is not None and cur.is_replay and state["task"] is not None and not state["task"].done():
                raise HTTPException(409, f"a replay session ({cur.session_id}) is already running; stop it first")
            token = token or base.market_api_token or ""  # server-side token if the reviewer gives none
            try:
                facts = await asyncio.to_thread(control.probe, url, token, sid)
            except control.ControlError as exc:
                raise HTTPException(exc.status, str(exc))
            sid = facts["session_id"]  # may be "" when the API has no session yet (agent adopts later)
            new = control.replay_settings(base, url, token, sid)
            await asyncio.to_thread(control.save_runtime, base, url, token, sid)
            await _halt()
            _launch(new)
            log.info("demo control: switched to replay session %s", sid)
        return {"started": True, "mode": "replay", "session": facts}

    @app.post("/control/stop")
    async def control_stop(request: Request):
        _check_key(request)
        base = state["base_settings"]
        if base is None:
            raise HTTPException(503, "service not configured")
        async with state["lock"]:
            await asyncio.to_thread(control.clear_runtime, base)
            await _halt()
            _launch(base)
        return {"stopped": True, "mode": "offline"}

    return app


app = create_app()
