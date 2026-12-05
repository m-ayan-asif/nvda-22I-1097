import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mock.mock_server import app
from nvda.client import MarketClient, send_with_retry
from nvda.config import load_settings
from nvda.evidence import (
    PREDICTION_LOG_FIELDS, AgentTrace, EvidenceOutbox, JsonlLog, PredictionLog, fit_details,
)
from nvda.client import serialize
from nvda.store import StateStore

TOKEN = "test-token"
HEX = "a" * 64


@pytest.fixture()
def tc():
    c = TestClient(app)
    yield c


def reset(tc, **kw):
    body = {"scenario": "clean", "events": 5, "window_seconds": 90, "token": TOKEN,
            "roll_no": "22I-1097", "session_id": "demo-01", "auto_seconds": 0}
    body.update(kw)
    tc.post("/admin/reset", json=body)


def mk_client(tc, token=TOKEN):
    return MarketClient("http://mock", token, timeout=5, transport=tc._transport)


def pred(sess, **kw):
    p = {"schema_version": "1.0", "roll_no": "22I-1097", "session_id": sess["session_id"],
         "event_id": sess["event_id"], "symbol": "NVDA", "as_of": sess["as_of"],
         "target_date": sess["next_session"], "status": "PREDICTED", "direction": "UP",
         "probability_up": 0.63, "model_version": "nvda-v1", "model_sha256": HEX,
         "trained_through": "2018-02-07", "data_sha256": HEX, "drift_detected": False,
         "reason_code": "OK"}
    p.update(kw)
    return p


def settings(tmp_path, mode="replay"):
    return load_settings({"DATA_MODE": mode, "ROLL_NO": "22I-1097", "SESSION_ID": "demo-01",
                          "MARKET_API_URL": "http://mock", "MARKET_API_TOKEN": TOKEN,
                          "EVIDENCE_PATH": str(tmp_path)})


def no_token_in(tmp_path: Path):
    for f in tmp_path.rglob("*.jsonl"):
        assert TOKEN not in f.read_text(encoding="utf-8"), f


# ------------------------------------------------------------------ store

def test_save_pending_idempotent_across_restart(tmp_path):
    db = tmp_path / "state.db"
    s = StateStore(db)
    p1 = {"event_id": "evt-0001", "probability_up": 0.61}
    assert s.save_pending("demo-01", "evt-0001", p1) == p1
    s.close()
    s2 = StateStore(db)  # simulated restart
    p2 = {"event_id": "evt-0001", "probability_up": 0.42}
    assert s2.save_pending("demo-01", "evt-0001", p2) == p1
    s2.attach_receipt("demo-01", "evt-0001", {"receipt_id": "r1"}, "ACCEPTED")
    d = s2.get_decision("demo-01", "evt-0001")
    assert d["payload"] == p1 and d["status"] == "ACCEPTED" and d["receipt"]["receipt_id"] == "r1"
    assert s2.latest_decision()["event_id"] == "evt-0001"
    assert len(s2.list_decisions("demo-01")) == 1


def test_store_history_settled_outbox_kv(tmp_path):
    s = StateStore(tmp_path / "state.db")
    df = pd.DataFrame({"date": ["2018-01-02", "2018-01-03"], "open": [1.0, 2.0], "high": [2.0, 3.0],
                       "low": [0.5, 1.5], "close": [1.5, 2.5], "volume": [10, 20]})
    s.upsert_history(df)
    s.upsert_history(df.assign(close=[1.6, 2.5]).iloc[:1])
    h = s.load_history()
    assert list(h.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert h["close"].tolist() == [1.6, 2.5]
    s.replace_history(df.iloc[1:])
    assert len(s.load_history()) == 1
    assert s.add_settled("demo-01", "evt-0001", "2018-01-02", "2018-01-03", 0.6, 1, 0.16)
    assert not s.add_settled("demo-01", "evt-0001", "2018-01-02", "2018-01-03", 0.6, 1, 0.16)
    assert len(s.list_settled("demo-01")) == 1 and len(s.list_settled()) == 1
    assert s.enqueue_evidence("e1", "demo-01", {"a": 1}) == {"a": 1}
    assert s.enqueue_evidence("e1", "demo-01", {"a": 2}) == {"a": 1}
    assert len(s.pending_evidence()) == 1
    s.mark_evidence("e1", None, "boom", final=True)
    assert s.pending_evidence() == []
    s.set("k", {"x": [1, 2]})
    assert s.get("k") == {"x": [1, 2]} and s.get("missing", 7) == 7


# ------------------------------------------------------------------ client

def test_prediction_201_then_identical_200_same_receipt_and_409(tc, tmp_path):
    reset(tc)
    tc.post("/admin/advance")
    c = mk_client(tc)
    sess = c.get_session().body
    p = pred(sess)
    plog = PredictionLog(tmp_path / "predictions.jsonl", "22I-1097", (TOKEN,))
    dl = datetime.now(UTC) + timedelta(seconds=60)
    r1 = send_with_retry(lambda: c.post_prediction(p), dl, plog.on_attempt("demo-01", sess["event_id"], p))
    assert r1.http_status == 201
    r2 = send_with_retry(lambda: c.post_prediction(p), dl, plog.on_attempt("demo-01", sess["event_id"], p))
    assert r2.http_status == 200 and r2.body["receipt_id"] == r1.body["receipt_id"]
    calls = []
    r3 = send_with_retry(lambda: c.post_prediction(pred(sess, probability_up=0.2, direction="DOWN")), dl,
                         lambda n, r: calls.append(n))
    assert r3.http_status == 409 and calls == [1]
    recs = plog.log.read()
    assert len(recs) == 2
    for rec in recs:
        assert set(rec) == set(PREDICTION_LOG_FIELDS)
        assert rec["payload"] == p
    assert recs[0]["receipt"]["receipt_id"] == r1.body["receipt_id"]
    no_token_in(tmp_path)


def test_401_wrong_token_no_retry_and_redacted(tc):
    reset(tc)
    c = mk_client(tc, token="wrong-secret-token")
    calls = []
    r = send_with_retry(c.get_session, datetime.now(UTC) + timedelta(seconds=30), lambda n, x: calls.append(n))
    assert r.http_status == 401 and calls == [1]
    assert "wrong-secret-token" not in (r.error or "") and "wrong-secret-token" not in repr(c)


def test_transport_error_logged_with_null_status(tmp_path):
    import httpx

    def boom(request):
        raise httpx.ConnectError("refused")

    c = MarketClient("http://x", TOKEN, transport=httpx.MockTransport(boom))
    plog = PredictionLog(tmp_path / "predictions.jsonl", "22I-1097", (TOKEN,))
    p = {"a": 1}
    r = send_with_retry(lambda: c.post_prediction(p), None, plog.on_attempt("demo-01", "evt-1", p),
                        max_attempts=3, sleep=lambda s: None)
    assert r.http_status is None
    recs = plog.log.read()
    assert [x["attempt_no"] for x in recs] == [1, 2, 3] and all(x["http_status"] is None for x in recs)


def test_flaky_eventually_succeeds(tc):
    reset(tc, scenario="flaky", flaky_rate=0.6)
    tc.post("/admin/advance")
    c = mk_client(tc)
    attempts = []
    sleeps = []
    sess = send_with_retry(c.get_session, datetime.now(UTC) + timedelta(seconds=60),
                           lambda n, r: attempts.append(r.http_status), sleep=sleeps.append).body
    assert sess["phase"] == "OPEN"
    p = pred(sess)
    r = send_with_retry(lambda: c.post_prediction(p), datetime.now(UTC) + timedelta(seconds=60),
                        lambda n, r: attempts.append(r.http_status), sleep=sleeps.append)
    assert r.http_status in (200, 201)
    assert all(s <= 5.0 for s in sleeps)


def test_retry_respects_deadline(tc):
    reset(tc, scenario="flaky", flaky_rate=1.0)
    c = mk_client(tc)
    t0 = time.monotonic()
    attempts = []
    r = send_with_retry(c.get_session, datetime.now(UTC) + timedelta(seconds=4.5),
                        lambda n, x: attempts.append(n))
    elapsed = time.monotonic() - t0
    assert r.http_status in (429, 503)
    assert elapsed < 2.6 and len(attempts) >= 2


def test_serialization_stable():
    p = {"b": 0.1, "a": "ü", "c": None}
    assert serialize(p) == serialize(json.loads(serialize(p)))
    assert "ü" in serialize(p).decode()


# ------------------------------------------------------------------ evidence

def test_agent_trace_evidence_ids_and_size(tmp_path):
    st = settings(tmp_path)
    store = StateStore(tmp_path / "state.db")
    tr = AgentTrace(st, store)
    e1 = tr.record("DRIFT_CHECK", "NOT_DETECTED", "evt-0001", "nvda-v1", {"statistic": 0.1})
    e2 = tr.record("DRIFT_CHECK", "NOT_DETECTED", "evt-0001", "nvda-v1", {"statistic": 0.2})
    assert e1 == "evt-0001-DRIFT_CHECK-01" and e2 == "evt-0001-DRIFT_CHECK-02"
    # restart: sequence continues, never reuses ids
    tr2 = AgentTrace(st, StateStore(tmp_path / "state.db"))
    assert tr2.record("DRIFT_CHECK", "X", "evt-0001", None, {}) == "evt-0001-DRIFT_CHECK-03"
    assert tr2.record("TRAIN", "OK", None, None, {}) == "session-TRAIN-01"
    long_id = tr2.record("ERROR", "E", "e" * 300, None, {})
    assert len(long_id) <= 128
    huge = {"bars": [{"date": f"d{i}", "v": i} for i in range(20000)], "blob": "x" * 200000,
            "token": TOKEN, "msg": f"auth {TOKEN}", "nan": float("nan")}
    eid = tr2.record("VALIDATE", "FAILED", "evt-0001", None, huge)
    item = next(x for x in store.pending_evidence() if x["evidence_id"] == eid)
    body = serialize(item["payload"])
    assert len(body) < 64 * 1024 and item["payload"]["details"]["truncated"] is True
    assert set(item["payload"]) == {"schema_version", "roll_no", "session_id", "event_id", "evidence_id",
                                    "timestamp_utc", "action", "outcome", "model_version", "details"}
    assert TOKEN not in body.decode()
    with pytest.raises(ValueError):
        tr2.record("BOGUS", "x")
    recs = JsonlLog(tmp_path / "agent_events.jsonl").read()
    for r in recs:
        assert {"timestamp_utc", "roll_no", "session_id", "event_id", "action", "outcome",
                "model_version", "details"} <= set(r)
    no_token_in(tmp_path)


def test_fit_details_small_untouched():
    env = {"details": {"a": 1}}
    assert fit_details(env) is env


def test_offline_mode_enqueues_nothing(tmp_path):
    st = settings(tmp_path, mode="offline")
    store = StateStore(tmp_path / "state.db")
    tr = AgentTrace(st, store)
    assert tr.record("PREDICT", "OK", None, "nvda-v1", {"p": 0.6}) is None
    assert store.pending_evidence() == []
    assert len(JsonlLog(tmp_path / "agent_events.jsonl").read()) == 1


async def test_outbox_delivers_to_mock(tc, tmp_path):
    reset(tc)
    tc.post("/admin/advance")
    st = settings(tmp_path)
    store = StateStore(tmp_path / "state.db")
    tr = AgentTrace(st, store)
    ok_id = tr.record("DRIFT_CHECK", "NOT_DETECTED", "evt-0001", "nvda-v1", {"statistic": 0.1, "threshold": 0.2})
    tr.record("TRAIN", "OK", None, None, {"x": 1})
    bad_id = tr.record("DRIFT_CHECK", "NOT_DETECTED", "evt-0099", None, {})  # unreleased -> 409
    receipts = JsonlLog(tmp_path / "agent_receipts.jsonl")
    ob = EvidenceOutbox(mk_client(tc), store, receipts, lambda: None, interval=0.01)
    ob.stop()
    await ob.run()
    rows = {r["evidence_id"]: r for r in store.list_evidence()}
    assert rows[ok_id]["status"] == "DELIVERED" and rows[ok_id]["receipt"]["receipt_id"]
    assert rows[bad_id]["status"] == "FAILED" and "409" in rows[bad_id]["last_error"]
    recs = receipts.read()
    assert len(recs) == 3
    for r in recs:
        assert {"timestamp_utc", "payload", "http_status", "receipt", "error"} <= set(r)
    # identical re-delivery yields 200 with original receipt
    res = mk_client(tc).post_agent_event(rows[ok_id]["payload"])
    assert res.http_status == 200 and res.body["receipt_id"] == rows[ok_id]["receipt"]["receipt_id"]
    # past deadline: nothing is sent
    tr.record("PROMOTE", "OK", "evt-0001", "nvda-v2", {})
    ob2 = EvidenceOutbox(mk_client(tc), store, receipts, lambda: datetime.now(UTC) - timedelta(seconds=1))
    assert ob2.flush_once() == 0 and store.count_pending_evidence() == 1
    no_token_in(tmp_path)


async def test_two_sessions_same_event_and_action(tc, tmp_path):
    store = StateStore(tmp_path / "state.db")
    receipts = JsonlLog(tmp_path / "agent_receipts.jsonl")
    ids = {}
    for sid in ("demo-01", "demo-02"):
        reset(tc, session_id=sid)
        tc.post("/admin/advance")
        st = load_settings({"DATA_MODE": "replay", "ROLL_NO": "22I-1097", "SESSION_ID": sid,
                            "MARKET_API_URL": "http://mock", "MARKET_API_TOKEN": TOKEN,
                            "EVIDENCE_PATH": str(tmp_path)})
        ids[sid] = AgentTrace(st, store).record("DRIFT_CHECK", "NOT_DETECTED", "evt-0001", None, {"s": 0.1})
        assert ids[sid] == "evt-0001-DRIFT_CHECK-01"
        ob = EvidenceOutbox(mk_client(tc), store, receipts, lambda: None, interval=0.01)
        ob.stop()
        await ob.run()
    rows = store.list_evidence()
    assert len(rows) == 2 and {r["session_id"] for r in rows} == {"demo-01", "demo-02"}
    assert all(r["status"] == "DELIVERED" for r in rows)
    assert store.get_evidence("demo-02", ids["demo-02"])["payload"]["session_id"] == "demo-02"


def test_nan_payload_returns_error_result(tc):
    r = mk_client(tc).post_prediction({"p": float("nan")})
    assert r.http_status is None and "ValueError" in r.error


def test_retry_after_uncapped_and_deadline_decides():
    import httpx

    c = MarketClient("http://x", TOKEN, transport=httpx.MockTransport(
        lambda req: httpx.Response(503, headers={"Retry-After": "8"}, json={"error_code": "U", "message": ""})))
    sleeps = []
    send_with_retry(c.get_session, None, None, max_attempts=2, sleep=sleeps.append)
    assert sleeps == [8.0]
    sleeps.clear()
    r = send_with_retry(c.get_session, datetime.now(UTC) + timedelta(seconds=6), None, sleep=sleeps.append)
    assert r.http_status == 503 and sleeps == []


def test_outbox_retry_after_and_auth_pending(tmp_path):
    import httpx

    status = {"code": 429}
    c = MarketClient("http://x", TOKEN, transport=httpx.MockTransport(
        lambda req: httpx.Response(status["code"], headers={"Retry-After": "60"},
                                   json={"error_code": "E", "message": ""})))
    store = StateStore(tmp_path / "state.db")
    tr = AgentTrace(settings(tmp_path), store)
    tr.record("DRIFT_CHECK", "OK", "evt-0001", None, {})
    receipts = JsonlLog(tmp_path / "agent_receipts.jsonl")
    ob = EvidenceOutbox(c, store, receipts, lambda: None)
    ob.flush_once()
    ob.flush_once()  # skipped: Retry-After not elapsed
    assert len(receipts.read()) == 1 and store.count_pending_evidence() == 1
    status["code"] = 401
    ob2 = EvidenceOutbox(c, store, receipts, lambda: None)
    ob2.flush_once()
    assert store.pending_evidence()[0]["status"] == "PENDING"
    status["code"] = 422
    EvidenceOutbox(c, store, receipts, lambda: None).flush_once()
    assert store.count_pending_evidence() == 0
    no_token_in(tmp_path)
