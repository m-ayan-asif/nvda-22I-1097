import copy
import json

import pytest
from fastapi.testclient import TestClient

from mock.mock_server import MALFORMED_EVENTS, REPAIR_EVENTS, app

H = {"Authorization": "Bearer test-token"}
HEX = "a" * 64


@pytest.fixture()
def client():
    c = TestClient(app)
    c.post("/admin/reset", json={"scenario": "clean", "events": 20, "window_seconds": 90,
                                 "token": "test-token", "roll_no": "22I-1097", "session_id": "demo-01",
                                 "auto_seconds": 0})
    return c


def _pred(sess, **kw):
    p = {"schema_version": "1.0", "roll_no": "22I-1097", "session_id": sess["session_id"],
         "event_id": sess["event_id"], "symbol": "NVDA", "as_of": sess["as_of"],
         "target_date": sess["next_session"], "status": "PREDICTED", "direction": "UP",
         "probability_up": 0.63, "model_version": "nvda-v1", "model_sha256": HEX,
         "trained_through": "2018-02-07", "data_sha256": HEX, "drift_detected": False,
         "reason_code": "OK"}
    p.update(kw)
    return p


def _ev(**kw):
    e = {"schema_version": "1.0", "roll_no": "22I-1097", "session_id": "demo-01",
         "event_id": "evt-0001", "evidence_id": "e1-drift", "timestamp_utc": "2026-12-05T10:00:15Z",
         "action": "DRIFT_CHECK", "outcome": "NOT_DETECTED", "model_version": "nvda-v1",
         "details": {"statistic": 0.1, "threshold": 0.2}}
    e.update(kw)
    return e


def test_auth_401(client):
    assert client.get("/v1/session").status_code == 401
    r = client.get("/v1/session", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401 and set(r.json()) == {"error_code", "message"}


def test_phase_progression(client):
    s = client.get("/v1/session", headers=H).json()
    assert s["phase"] == "WAITING" and s["event_id"] is None and s["as_of"] is None
    assert s["mode"] == "REPLAY" and s["poll_seconds"] == 5
    s = client.post("/admin/advance").json()
    assert s["phase"] == "OPEN" and s["event_id"] == "evt-0001" and s["as_of"] == "2018-02-08"
    assert s["next_session"] == "2018-02-09" and s["deadline_utc"]
    s = client.post("/admin/advance").json()
    assert s["phase"] == "CLOSED" and s["event_id"] == "evt-0001"
    s = client.post("/admin/advance").json()
    assert s["event_id"] == "evt-0002" and s["as_of"] == "2018-02-09" and s["next_session"] == "2018-02-12"
    for _ in range(100):
        s = client.post("/admin/advance").json()
    assert s["phase"] == "FINISHED" and s["event_id"] is None and s["next_session"] is None
    assert s["deadline_utc"] is None and s["evidence_deadline_utc"]
    bars = client.get("/v1/bars?limit=5", headers=H).json()["bars"]
    assert bars[-1]["date"] == s["as_of"]


def test_bars_visibility(client):
    w = client.get("/v1/bars?limit=1500", headers=H).json()
    assert w["event_id"] is None and w["as_of"] is None and w["bars"][-1]["date"] == "2018-02-07"
    assert len(w["bars"]) <= 1500
    assert client.get("/v1/bars?limit=0", headers=H).status_code == 422
    for k in range(1, 6):
        s = client.post("/admin/advance").json()
        b = client.get("/v1/bars?limit=10", headers=H).json()
        assert b["event_id"] == s["event_id"] and b["as_of"] == s["as_of"]
        assert len(b["bars"]) == 10
        assert all(r["date"] <= s["as_of"] for r in b["bars"])
        assert b["bars"][-1]["date"] == s["as_of"]
        dates = [r["date"] for r in b["bars"]]
        assert dates == sorted(dates)
        client.post("/admin/advance")


def test_prediction_idempotency(client):
    s = client.post("/admin/advance").json()
    p = _pred(s)
    r1 = client.post("/v1/predictions", headers=H, json=p)
    assert r1.status_code == 201 and r1.json()["status"] == "ACCEPTED"
    r2 = client.post("/v1/predictions", headers=H, json=p)
    assert r2.status_code == 200 and r2.json() == r1.json()
    r3 = client.post("/v1/predictions", headers=H,
                     json=_pred(s, probability_up=0.4, direction="DOWN"))
    assert r3.status_code == 409
    client.post("/admin/advance")  # close
    assert client.post("/v1/predictions", headers=H, json=p).status_code == 200
    s2 = client.post("/admin/advance").json()
    # stale event after close
    assert client.post("/v1/predictions", headers=H,
                       json=_pred(s, model_version="other")).status_code == 409
    assert client.post("/v1/predictions", headers=H, json=_pred(s2)).status_code == 201
    st = client.get("/admin/state").json()
    assert len(st["predictions"]) == 2


def test_prediction_422_403(client):
    s = client.post("/admin/advance").json()
    bad = [
        _pred(s, direction="DOWN"),
        _pred(s, probability_up=1.5),
        _pred(s, status="ABSTAINED"),
        _pred(s, reason_code="NOPE"),
        _pred(s, model_sha256="ABC"),
        _pred(s, data_sha256=None),
        _pred(s, trained_through="2099-01-01"),
        _pred(s, target_date="2018-02-10"),
        _pred(s, drift_detected="no"),
        {k: v for k, v in _pred(s).items() if k != "symbol"},
        {**_pred(s), "extra": 1},
    ]
    for b in bad:
        r = client.post("/v1/predictions", headers=H, json=b)
        assert r.status_code == 422, b
        assert set(r.json()) == {"error_code", "message"}
    r = client.post("/v1/predictions", headers={**H, "Content-Type": "application/json"},
                    content="{not json")
    assert r.status_code == 422
    assert client.post("/v1/predictions", headers=H, json=_pred(s, roll_no="22I-0001")).status_code == 403
    assert client.post("/v1/predictions", headers=H, json=_pred(s, session_id="x")).status_code == 403
    ab = _pred(s, status="ABSTAINED", direction=None, probability_up=None, reason_code="INVALID_DATA",
               data_sha256=None, model_sha256=None, model_version=None, trained_through=None)
    assert client.post("/v1/predictions", headers=H, json=ab).status_code == 201


def test_waiting_rejects_prediction(client):
    s = client.post("/admin/advance").json()
    p = _pred(s)
    client.post("/admin/reset", json={"scenario": "clean", "events": 20})
    assert client.post("/v1/predictions", headers=H, json=p).status_code == 409


def test_evidence(client):
    e = _ev()
    assert client.post("/v1/agent-events", headers=H, json=e).status_code == 409  # unreleased event
    client.post("/admin/advance")
    r1 = client.post("/v1/agent-events", headers=H, json=e)
    assert r1.status_code == 201
    r2 = client.post("/v1/agent-events", headers=H, json=e)
    assert r2.status_code == 200 and r2.json() == r1.json()
    assert client.post("/v1/agent-events", headers=H, json=_ev(outcome="DETECTED")).status_code == 409
    assert client.post("/v1/agent-events", headers=H,
                       json=_ev(evidence_id="s1", event_id=None, action="TRAIN")).status_code == 201
    big = _ev(evidence_id="big", details={"blob": "x" * (65 * 1024)})
    assert client.post("/v1/agent-events", headers=H, json=big).status_code == 413
    for b in [_ev(evidence_id="a" * 129), _ev(evidence_id="z", action="DANCE"),
              _ev(evidence_id="z", details=[]), _ev(evidence_id="z", timestamp_utc="yesterday"),
              _ev(evidence_id="z", outcome="")]:
        assert client.post("/v1/agent-events", headers=H, json=b).status_code == 422, b
    assert client.post("/v1/agent-events", headers=H, json=_ev(evidence_id="z", roll_no="x")).status_code == 403


def _snapshot_at(client, k):
    while True:
        s = client.post("/admin/advance").json()
        if s["phase"] == "OPEN" and s["event_id"] == "evt-%04d" % k:
            return client.get("/v1/bars?limit=20", headers=H).json()["bars"]


def test_malformed_scenario(client):
    client.post("/admin/reset", json={"scenario": "malformed", "events": 20})
    seen = {}
    for k in sorted(MALFORMED_EVENTS):
        seen[MALFORMED_EVENTS[k]] = _snapshot_at(client, k)
    assert seen["null_close"][-1]["close"] is None
    d = [r["date"] for r in seen["duplicate_date"]]
    assert len(d) != len(set(d))
    assert seen["negative_volume"][-1]["volume"] < 0
    assert seen["high_lt_low"][-1]["high"] < seen["high_lt_low"][-1]["low"]


def test_repair_scenario(client):
    client.post("/admin/reset", json={"scenario": "repair", "events": 20})
    k = min(REPAIR_EVENTS)
    bad = _snapshot_at(client, k)
    good = _snapshot_at(client, k + 1)
    target = bad[-3]
    assert target["close"] > target["high"]
    fixed = next(r for r in good if r["date"] == target["date"])
    assert fixed["low"] <= fixed["close"] <= fixed["high"]


def test_shock_and_flaky(client):
    client.post("/admin/reset", json={"scenario": "clean", "events": 20})
    base = _snapshot_at(client, 15)
    client.post("/admin/reset", json={"scenario": "volume_shock", "events": 20})
    shocked = _snapshot_at(client, 15)
    assert shocked[-1]["volume"] == pytest.approx(5 * base[-1]["volume"], rel=1e-6, abs=5)
    assert shocked[-7]["volume"] == base[-7]["volume"]  # event 9: before shock
    client.post("/admin/reset", json={"scenario": "flaky", "events": 20})
    codes = [client.get("/v1/session", headers=H).status_code for _ in range(100)]
    assert {200, 429, 503} <= set(codes)
    for _ in range(50):
        r = client.get("/v1/session", headers=H)
        if r.status_code in (429, 503):
            assert r.headers["Retry-After"] == "1"
            break
