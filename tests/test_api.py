"""REST API tests with a fake agent (no network, no real agent loop)."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from nvda.api import STATUS_KEYS, create_app
from nvda.config import load_settings

REQUIRED_METRICS = [
    'nvda_predictions_total{status="PREDICTED"}',
    'nvda_predictions_total{status="ABSTAINED"}',
    "nvda_data_validation_failures_total",
    "nvda_drift_detected",
    'nvda_model_retrains_total{outcome="promoted"}',
    'nvda_model_retrains_total{outcome="rejected"}',
    'nvda_model_retrains_total{outcome="failed"}',
    "nvda_prediction_latency_seconds_bucket",
    "nvda_submission_failures_total",
]


class FakeAgent:
    def __init__(self):
        self.latest_payload = None
        self.model_version = None
        self.ran = False

    async def run(self):
        self.ran = True

    def status(self):
        return {"roll_no": "22I-1097", "last_event_id": None, "state": "WAITING", "last_action": None,
                "model_version": self.model_version, "drift_detected": False, "last_receipt_id": None}


def _settings(tmp_path: Path, **env):
    base = {"ROLL_NO": "22I-1097", "EVIDENCE_PATH": str(tmp_path), "MODELS_DIR": str(tmp_path / "m"),
            "MARKET_API_TOKEN": "supersecret"}
    base.update(env)
    return load_settings(base)


def test_endpoints_with_fake_agent(tmp_path):
    agent = FakeAgent()
    app = create_app(_settings(tmp_path), agent=agent)
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json() == {"status": "ok", "roll_no": "22I-1097"}

        r = c.get("/ready")
        assert r.status_code == 503 and r.json()["ready"] is False

        agent.model_version = "m1"
        r = c.get("/ready")
        assert r.status_code == 200 and r.json() == {"ready": True, "model_version": "m1"}

        assert c.get("/prediction/latest").status_code == 404
        assert "error_code" in c.get("/prediction/latest").json()
        agent.latest_payload = {"event_id": "e1", "status": "PREDICTED", "probability_up": 0.6}
        r = c.get("/prediction/latest")
        assert r.status_code == 200 and r.json()["event_id"] == "e1"

        r = c.get("/agent/status")
        assert r.status_code == 200
        assert set(STATUS_KEYS) <= set(r.json())

        r = c.get("/metrics")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
        for name in REQUIRED_METRICS:
            assert name in r.text, name
        assert "_created" not in r.text
        for r2 in (c.get("/health"), c.get("/agent/status"), c.get("/ready"), r):
            assert "supersecret" not in r2.text
    assert agent.ran


def test_replay_config_error_ready_503_health_200(tmp_path):
    s = _settings(tmp_path, DATA_MODE="replay")  # missing URL + SESSION_ID
    app = create_app(s, agent=FakeAgent())
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        r = c.get("/ready")
        assert r.status_code == 503 and r.json()["reason"] == "CONFIG_ERROR"
        assert c.get("/agent/status").json()["state"] == "CONFIG_ERROR"


def test_degraded_without_agent(tmp_path):
    app = create_app(_settings(tmp_path), start_agent=False)
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 503
        st = c.get("/agent/status").json()
        assert st["roll_no"] == "22I-1097" and st["drift_detected"] is False
