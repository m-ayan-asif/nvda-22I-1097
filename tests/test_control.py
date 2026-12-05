"""Hosted-demo control plane: pop-up connect -> validated -> agent switched to replay."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import stat

import pytest
from fastapi.testclient import TestClient

import nvda.api as api
from nvda import control
from nvda.config import load_settings

TOKEN = "tok-very-secret-123"


class LoopAgent:
    built: list = []

    def __init__(self, settings):
        self.settings = settings
        self.stopped = False
        self._ev = None
        LoopAgent.built.append(self)

    async def run(self):
        self._ev = asyncio.Event()
        if self.stopped:
            return
        await self._ev.wait()

    def stop(self):
        self.stopped = True
        if self._ev is not None:
            self._ev.set()

    def status(self):
        s = self.settings
        return {"roll_no": s.roll_no, "state": "WAITING" if s.is_replay else "OFFLINE_READY",
                "data_mode": s.data_mode, "session_id": s.session_id, "market_api_token": s.market_api_token}


@pytest.fixture
def env(tmp_path, monkeypatch):
    LoopAgent.built = []
    monkeypatch.setattr(api, "_build_agent", lambda s: LoopAgent(s))
    probes = []

    def fake_probe(url, token, sid, timeout=6.0):
        probes.append((url, token, sid))
        if token != TOKEN:
            raise control.ControlError("market API rejected the bearer token (HTTP 401)", 400)
        return {"session_id": sid, "phase": "WAITING", "symbol": "NVDA"}

    monkeypatch.setattr(control, "probe", fake_probe)
    monkeypatch.delenv("CONTROL_KEY", raising=False)
    s = load_settings({"ROLL_NO": "22I-1097", "DATA_MODE": "offline", "EVIDENCE_PATH": str(tmp_path / "ev"),
                       "MODELS_DIR": str(tmp_path / "m"), "DATASET_PATH": str(tmp_path / "none.csv")})
    return s, probes, tmp_path


BODY = {"market_api_url": "https://market.example/", "market_api_token": TOKEN, "session_id": "sess-1"}


def test_index_serves_popup(env):
    s, _, _ = env
    with TestClient(api.create_app(s)) as c:
        r = c.get("/")
        assert r.status_code == 200 and 'id="modal"' in r.text and "/control/start" in r.text
        assert c.get("/control/info").json()["mode"] == "offline"


def test_start_switches_agent_to_replay_without_leaking_token(env):
    s, probes, tmp = env
    with TestClient(api.create_app(s)) as c:
        r = c.post("/control/start", json=BODY)
        assert r.status_code == 200, r.text
        assert TOKEN not in r.text
        assert probes == [("https://market.example", TOKEN, "sess-1")]
        assert LoopAgent.built[0].stopped and not LoopAgent.built[-1].stopped
        live = LoopAgent.built[-1].settings
        assert live.is_replay and live.session_id == "sess-1" and live.roll_no == "22I-1097"
        info = c.get("/control/info").json()
        assert info["mode"] == "replay" and info["market_api_host"] == "market.example"
        for path in ("/control/info", "/agent/status", "/control/events", "/"):
            assert TOKEN not in c.get(path).text
        # a second visitor cannot hijack a running session
        assert c.post("/control/start", json={**BODY, "session_id": "other"}).status_code == 409
        rc = tmp / "ev" / control.RUNTIME_FILE
        assert stat.S_IMODE(os.stat(rc).st_mode) == 0o600
        # stop -> back to offline, persisted connection removed
        assert c.post("/control/stop").json()["mode"] == "offline"
        assert not rc.exists() and not LoopAgent.built[-1].settings.is_replay


def test_restart_resumes_persisted_session(env):
    s, _, _ = env
    with TestClient(api.create_app(s)) as c:
        assert c.post("/control/start", json=BODY).status_code == 200
    LoopAgent.built = []
    with TestClient(api.create_app(s)) as c:  # container restart
        assert LoopAgent.built[0].settings.session_id == "sess-1"
        assert c.get("/control/info").json()["mode"] == "replay"


@pytest.mark.parametrize("patch,code", [
    ({"market_api_url": "ftp://x"}, 400),
    ({"market_api_url": "not a url"}, 400),
    ({"market_api_token": "has space"}, 400),
    ({"session_id": "bad id; drop"}, 400),
    ({"market_api_token": "wrong-token"}, 400),
])
def test_invalid_connection_rejected_and_agent_untouched(env, patch, code):
    s, _, tmp = env
    with TestClient(api.create_app(s)) as c:
        r = c.post("/control/start", json={**BODY, **patch})
        assert r.status_code == code
        assert len(LoopAgent.built) == 1 and not LoopAgent.built[0].stopped
        assert not (tmp / "ev" / control.RUNTIME_FILE).exists()


def test_control_key_enforced_when_configured(env, monkeypatch):
    s, _, _ = env
    monkeypatch.setenv("CONTROL_KEY", "k1")
    with TestClient(api.create_app(s)) as c:
        assert c.post("/control/start", json=BODY).status_code == 403
        assert c.post("/control/start", json=BODY, headers={"X-Control-Key": "k1"}).status_code == 200


def test_dataset_bootstrap_verifies_md5(env, monkeypatch):
    s, _, tmp = env
    data = b"date,open\n2018-01-02,1\n"

    class R:
        content = data

        def raise_for_status(self):
            pass

    monkeypatch.setattr(control.httpx, "get", lambda *a, **k: R())
    assert control.ensure_dataset(s, "https://blob/x", "0" * 32) == "md5_mismatch"
    assert not (tmp / "none.csv").exists()
    assert control.ensure_dataset(s, "https://blob/x", hashlib.md5(data).hexdigest()) == "downloaded"
    assert (tmp / "none.csv").read_bytes() == data
    assert control.ensure_dataset(s, "https://blob/x", "0" * 32) == "present"


def test_events_tail_is_scrubbed(env):
    s, _, tmp = env
    (tmp / "ev").mkdir(parents=True)
    (tmp / "ev" / "agent_events.jsonl").write_text(
        json.dumps({"timestamp_utc": "t", "action": "PREDICT", "outcome": "SUBMITTED", "event_id": "e1",
                    "details": {"token": TOKEN}}) + "\n")
    ev = control.tail_events(s)
    assert ev[0]["action"] == "PREDICT" and TOKEN not in json.dumps(ev)


def test_url_only_start_discovers_session(env, monkeypatch):
    s, _, _ = env
    seen = []

    def anon_probe(url, token, sid, timeout=6.0):
        seen.append((token, sid))
        return {"session_id": sid or "live-77", "phase": "OPEN", "symbol": "NVDA"}

    monkeypatch.setattr(control, "probe", anon_probe)
    with TestClient(api.create_app(s)) as c:
        r = c.post("/control/start", json={"market_api_url": "https://market.example"})
        assert r.status_code == 200, r.text
        assert seen == [("", "")]
        live = LoopAgent.built[-1].settings
        assert live.is_replay and live.session_id == "live-77" and not live.market_api_token
        live.validate_replay()  # token optional on the hosted-demo path


def test_probe_discovers_session_and_sends_no_auth_without_token(monkeypatch):
    import httpx as _httpx
    calls = []

    def handler(req):
        calls.append(req)
        return _httpx.Response(200, json={"session_id": "sess-9", "phase": "WAITING"})

    real = control.MarketClient

    def mk(url, token, timeout=6.0):
        return real(url, token, timeout=timeout, transport=_httpx.MockTransport(handler))

    monkeypatch.setattr(control, "MarketClient", mk)
    assert control.probe("https://m.example", "", "")["session_id"] == "sess-9"
    assert "authorization" not in calls[0].headers and calls[0].url.path == "/v1/session"
    control.probe("https://m.example", "t1", "sess-9")
    assert calls[1].headers["authorization"] == "Bearer t1"
    with pytest.raises(control.ControlError):
        control.probe("https://m.example", "", "other")


def test_env_replay_still_requires_token():
    from nvda.config import ConfigError
    s = load_settings({"ROLL_NO": "22I-1097", "DATA_MODE": "replay", "MARKET_API_URL": "https://x",
                       "SESSION_ID": "s"})
    with pytest.raises(ConfigError):
        s.validate_replay()
