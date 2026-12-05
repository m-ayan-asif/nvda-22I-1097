from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mock.mock_server import (
    MALFORMED_EVENTS, RACE_EVENT, REPAIR_EVENTS, SILENT_CORRECTION_EVENTS, SILENT_OFFSET, app,
)

H = {"Authorization": "Bearer test-token"}
HEX = "a" * 64
from tests.dataset import DATASET, HAVE_DATASET

pytestmark = pytest.mark.skipif(not HAVE_DATASET, reason="data/nvda.csv missing (run `dvc pull -r azure-public`)")


def _reset(c, **kw):
    return c.post("/admin/reset", json={"dataset": DATASET, "events": 20, "auto_seconds": 0, **kw})


@pytest.fixture()
def client():
    c = TestClient(app)
    _reset(c, scenario="clean", window_seconds=90, token="test-token", roll_no="22I-1097",
           session_id="demo-01")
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
    _reset(client, scenario="clean")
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
    _reset(client, scenario="malformed")
    seen = {}
    for k in sorted(MALFORMED_EVENTS):
        seen[MALFORMED_EVENTS[k]] = _snapshot_at(client, k)
    assert seen["null_close"][-1]["close"] is None
    d = [r["date"] for r in seen["duplicate_date"]]
    assert len(d) != len(set(d))
    assert seen["negative_volume"][-1]["volume"] < 0
    assert seen["high_lt_low"][-1]["high"] < seen["high_lt_low"][-1]["low"]
    assert isinstance(seen["string_close"][-1]["close"], str)
    assert seen["float_volume"][-1]["volume"] == 1.5
    assert "volume" not in seen["missing_key"][-1]
    assert seen["bad_date"][-1]["date"].endswith("-32")


def test_repair_scenario(client):
    _reset(client, scenario="repair")
    k = min(REPAIR_EVENTS)
    bad = _snapshot_at(client, k)
    good = _snapshot_at(client, k + 1)
    target = bad[-3]
    assert target["close"] > target["high"]
    fixed = next(r for r in good if r["date"] == target["date"])
    assert fixed["low"] <= fixed["close"] <= fixed["high"]


def test_shock_and_flaky(client):
    _reset(client, scenario="clean")
    base = _snapshot_at(client, 15)
    _reset(client, scenario="volume_shock")
    shocked = _snapshot_at(client, 15)
    assert shocked[-1]["volume"] == pytest.approx(5 * base[-1]["volume"], rel=1e-6, abs=5)
    assert shocked[-7]["volume"] == base[-7]["volume"]  # event 9: before shock
    _reset(client, scenario="flaky")
    codes = [client.get("/v1/session", headers=H).status_code for _ in range(100)]
    assert {200, 429, 503} <= set(codes)
    for _ in range(50):
        r = client.get("/v1/session", headers=H)
        if r.status_code in (429, 503):
            assert r.headers["Retry-After"] == "1"
            break


def test_silent_correction(client):
    _reset(client, scenario="clean")
    j = min(SILENT_CORRECTION_EVENTS)
    clean = _snapshot_at(client, j)
    _reset(client, scenario="repair")
    before = _snapshot_at(client, j - 1)
    after = _snapshot_at(client, j)
    later = _snapshot_at(client, j + 2)
    target = after[-SILENT_OFFSET]
    orig = next(r for r in before if r["date"] == target["date"])
    assert target["close"] != orig["close"]
    assert orig == next(r for r in clean if r["date"] == target["date"])
    assert target["low"] <= target["close"] <= target["high"]
    assert next(r for r in later if r["date"] == target["date"]) == target


def test_race_scenario(client):
    _reset(client, scenario="race")
    _snapshot_at(client, RACE_EVENT - 1)
    client.post("/admin/advance")
    s = client.post("/admin/advance").json()
    assert s["event_id"] == "evt-%04d" % RACE_EVENT
    b1 = client.get("/v1/bars?limit=5", headers=H).json()
    assert b1["event_id"] == "evt-%04d" % (RACE_EVENT + 1) and b1["as_of"] > s["as_of"]
    b2 = client.get("/v1/bars?limit=5", headers=H).json()
    assert b2["event_id"] == s["event_id"] and b2["as_of"] == s["as_of"]


def test_predicted_requires_ok_and_error_shapes(client):
    s = client.post("/admin/advance").json()
    r = client.post("/v1/predictions", headers=H, json=_pred(s, reason_code="DRIFT_UNSAFE"))
    assert r.status_code == 422
    r = client.get("/v1/nope", headers=H)
    assert r.status_code == 404 and set(r.json()) == {"error_code", "message"}
    r = client.get("/v1/bars?limit=abc", headers=H)
    assert r.status_code == 422 and set(r.json()) == {"error_code", "message"}


def test_env_fallbacks(monkeypatch):
    from mock.mock_server import MockState
    for n in ("MOCK_TOKEN", "MOCK_ROLL_NO", "MOCK_SESSION_ID", "MOCK_DATASET"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("MARKET_API_TOKEN", "tok")
    monkeypatch.setenv("ROLL_NO", "22I-0001")
    monkeypatch.setenv("SESSION_ID", "sess-x")
    monkeypatch.setenv("DATASET_PATH", DATASET)
    st = MockState(events=3)
    assert (st.token, st.roll_no, st.session_id) == ("tok", "22I-0001", "sess-x")
    assert st.history["date"].iloc[-1] == "2018-02-07"
