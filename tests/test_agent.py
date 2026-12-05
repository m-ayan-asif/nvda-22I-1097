"""End-to-end agent tests against the in-process mock instructor API (no network)."""
from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import nvda.agent as agent_mod
from mock.mock_server import RACE_EVENT, app as mock_app
from nvda import policy
from nvda.agent import Agent, blend_weight
from nvda.client import Result
from nvda.config import load_settings
from nvda.data import canonical_sha256, load_dataset
from nvda.drift import DriftResult
from nvda.evidence import PREDICTION_LOG_FIELDS
from nvda.gate import GateResult
from nvda.registry import ModelRegistry
from nvda.train import train_candidate

from tests.dataset import DATASET, HAVE_DATASET

pytestmark = pytest.mark.skipif(not HAVE_DATASET, reason="data/nvda.csv missing (run `dvc pull -r azure-public`)")
TOKEN, ROLL, SID = "test-token", "22I-1097", "demo-01"


@pytest.fixture(autouse=True)
def _no_mlflow_server(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


@pytest.fixture(scope="module")
def champion_dir(tmp_path_factory):
    """A models dir with a promoted champion trained on the dev CSV (trained once per module)."""
    d = tmp_path_factory.mktemp("champion")
    cand = train_candidate(load_dataset(DATASET), d, "test-template", None)
    ModelRegistry(d).promote(cand)
    return d


@pytest.fixture()
def mock():
    tc = TestClient(mock_app)

    def reset(**kw):
        body = {"dataset": DATASET, "events": 4, "auto_seconds": 0, "window_seconds": 30, "token": TOKEN,
                "roll_no": ROLL, "session_id": SID, "scenario": "clean", **kw}
        assert tc.post("/admin/reset", json=body).status_code == 200
    tc.reset = reset
    reset()
    return tc


def _settings(tmp_path: Path, **env):
    base = {"ROLL_NO": ROLL, "DATA_MODE": "replay", "DATASET_PATH": DATASET, "MARKET_API_URL": "http://mock",
            "MARKET_API_TOKEN": TOKEN, "SESSION_ID": SID, "EVIDENCE_PATH": str(tmp_path / "evidence"),
            "MODELS_DIR": str(tmp_path / "models")}
    base.update(env)
    return load_settings({k: v for k, v in base.items() if v is not None})


def _agent(tmp_path, tc, champion_dir=None, **env) -> Agent:
    if champion_dir is not None and not (tmp_path / "models").exists():
        shutil.copytree(champion_dir, tmp_path / "models")
    return Agent.from_settings(_settings(tmp_path, **env), transport=tc._transport, poll_interval=0.03,
                               use_process=False, outbox_interval=0.03)


async def wait_for(cond, timeout=20.0, what=""):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        try:
            if cond():
                return
        except Exception:  # noqa: BLE001 - store may not exist yet
            pass
        await asyncio.sleep(0.02)
    raise AssertionError(f"timeout waiting for {what or cond}")


def _decided(agent, k):
    d = agent.store.get_decision(SID, "evt-%04d" % k)
    return d is not None and d["receipt"] is not None


async def _run_events(tc, agent, n, after_event=None):
    for k in range(1, n + 1):
        tc.post("/admin/advance")  # OPEN evt-k
        await wait_for(lambda: _decided(agent, k), what=f"receipt evt-{k}")
        if after_event:
            await after_event(k)
        tc.post("/admin/advance")  # CLOSED


async def _start(agent):
    task = asyncio.create_task(agent.run())
    await wait_for(lambda: agent.state == "WAITING" and agent._warmup_done, what="WAITING + warm-up merged")
    return task


async def _stop(agent, task):
    agent.stop()
    await asyncio.wait_for(task, timeout=10)


def _events(agent):
    p = Path(agent.settings.evidence_path) / "agent_events.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _preds(agent):
    p = Path(agent.settings.evidence_path) / "predictions.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


# --------------------------------------------------------------------- (a) clean run
async def test_clean_run_one_accepted_decision_per_event(tmp_path, mock):
    agent = _agent(tmp_path, mock)  # fresh models dir -> bootstrap training
    task = await _start(agent)
    await _run_events(mock, agent, 4)
    mock.post("/admin/advance")  # FINISHED
    await wait_for(lambda: agent.state == "FINISHED", what="FINISHED")
    await wait_for(lambda: agent.store.count_pending_evidence() == 0, what="evidence drained")
    await _stop(agent, task)

    st = mock.get("/admin/state").json()
    assert len(st["predictions"]) == 4
    decisions = agent.store.list_decisions(SID)
    assert [d["event_id"] for d in decisions] == ["evt-%04d" % k for k in range(1, 5)]
    snaps = Path(agent.settings.evidence_path) / "snapshots" / SID
    for d in decisions:
        assert d["status"] == "ACCEPTED" and d["receipt"]["receipt_id"]
        p = d["payload"]
        assert p["status"] == "PREDICTED" and p["reason_code"] == "OK" and p["schema_version"] == "1.0"
        assert p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
        assert p["trained_through"] <= p["as_of"] < p["target_date"]
        raw = json.loads((snaps / f"{d['event_id']}.json").read_text())
        assert p["data_sha256"] == canonical_sha256(raw["bars"])
    accepted = {(r["payload"]["event_id"]): r["payload"] for r in st["predictions"]}
    assert all(accepted[d["event_id"]] == d["payload"] for d in decisions)

    recs = _preds(agent)
    assert all(set(r) == set(PREDICTION_LOG_FIELDS) for r in recs)
    assert sorted(r["http_status"] for r in recs) == [201] * 4
    assert all(r["receipt"]["receipt_id"] and r["error"] is None and r["roll_no"] == ROLL for r in recs)
    assert TOKEN not in (Path(agent.settings.evidence_path) / "predictions.jsonl").read_text()

    actions = [e["action"] for e in _events(agent)]
    assert actions[:2] == ["TRAIN", "QUALITY_CHECK"] and "PROMOTE" in actions  # bootstrap
    central = [e["payload"] for e in st["evidence"]]
    drift_events = {e["event_id"] for e in central if e["action"] == "DRIFT_CHECK"}
    assert drift_events == {"evt-%04d" % k for k in range(1, 5)}
    dc = next(e for e in central if e["action"] == "DRIFT_CHECK")
    assert {"statistic", "threshold", "window"} <= set(dc["details"])
    assert agent.status()["last_receipt_id"] == decisions[-1]["receipt"]["receipt_id"]
    assert agent.latest_payload == decisions[-1]["payload"]


# --------------------------------------------------------------------- (b) restart
async def test_restart_mid_session_no_second_decision(tmp_path, mock, champion_dir):
    a1 = _agent(tmp_path, mock, champion_dir)
    t1 = await _start(a1)
    mock.post("/admin/advance")
    await wait_for(lambda: _decided(a1, 1))
    mock.post("/admin/advance")
    mock.post("/admin/advance")  # evt-2 OPEN
    await wait_for(lambda: _decided(a1, 2))
    await _stop(a1, t1)
    first = a1.store.get_decision(SID, "evt-0002")

    a2 = _agent(tmp_path, mock, champion_dir)  # same evidence + models dirs
    t2 = asyncio.create_task(a2.run())  # evt-2 is still OPEN: never WAITING
    await wait_for(lambda: a2.state == "SUBMITTED" and a2.last_event_id == "evt-0002", what="a2 sees evt-2")
    await asyncio.sleep(0.2)  # several polls of the same OPEN event
    mock.post("/admin/advance")
    mock.post("/admin/advance")  # evt-3
    await wait_for(lambda: _decided(a2, 3))
    await _stop(a2, t2)

    assert a2.store.get_decision(SID, "evt-0002") == first
    assert len(a2.store.list_decisions(SID)) == 3
    recs = _preds(a2)
    assert [r["event_id"] for r in recs] == ["evt-0001", "evt-0002", "evt-0003"]
    assert all(r["http_status"] == 201 for r in recs)
    assert len(mock.get("/admin/state").json()["predictions"]) == 3


async def test_pending_payload_is_resent_unchanged_after_crash(tmp_path, mock, champion_dir):
    """Crash between persist and send: the stored envelope (not a new forecast) is submitted."""
    a = _agent(tmp_path, mock, champion_dir)
    t = await _start(a)
    await _stop(a, t)
    s = mock.post("/admin/advance").json()
    stored = {"schema_version": "1.0", "roll_no": ROLL, "session_id": SID, "event_id": s["event_id"],
              "symbol": "NVDA", "as_of": s["as_of"], "target_date": s["next_session"], "status": "PREDICTED",
              "direction": "DOWN", "probability_up": 0.4321, "model_version": a.serving.version,
              "model_sha256": a.serving.sha256, "trained_through": a.serving.trained_through,
              "data_sha256": "b" * 64, "drift_detected": False, "reason_code": "OK"}
    a.store.save_pending(SID, s["event_id"], stored)
    a2 = _agent(tmp_path, mock, champion_dir)
    t2 = asyncio.create_task(a2.run())
    await wait_for(lambda: _decided(a2, 1))
    await _stop(a2, t2)
    assert mock.get("/admin/state").json()["predictions"][0]["payload"] == stored


# --------------------------------------------------------------------- (c) malformed
async def test_malformed_as_of_bar_abstains_invalid_data(tmp_path, mock, champion_dir):
    mock.reset(scenario="malformed", events=3)  # event 3: null close on the as_of bar
    agent = _agent(tmp_path, mock, champion_dir)
    task = await _start(agent)
    await _run_events(mock, agent, 3)
    await _stop(agent, task)
    d = agent.store.get_decision(SID, "evt-0003")
    p = d["payload"]
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA"
    assert p["direction"] is None and p["probability_up"] is None and isinstance(p["drift_detected"], bool)
    assert d["status"] == "ACCEPTED" and d["receipt"]
    raw = json.loads((Path(agent.settings.evidence_path) / "snapshots" / SID / "evt-0003.json").read_text())
    assert raw["bars"][-1]["close"] is None  # the original received snapshot is preserved
    assert agent.store.get_decision(SID, "evt-0001")["payload"]["status"] == "PREDICTED"
    assert any(e["action"] == "VALIDATE" and e["outcome"] == "FAILED" for e in _events(agent))


# --------------------------------------------------------------------- (d) race
async def test_race_mismatched_snapshot_is_discarded(tmp_path, mock, champion_dir):
    mock.reset(scenario="race", events=RACE_EVENT + 1)
    agent = _agent(tmp_path, mock, champion_dir)
    task = await _start(agent)
    sessions = {}

    async def remember(k):
        sessions[k] = mock.get("/v1/session", headers={"Authorization": f"Bearer {TOKEN}"}).json()
    await _run_events(mock, agent, RACE_EVENT, after_event=remember)
    await _stop(agent, task)
    evs = _events(agent)
    assert any(e["action"] == "FETCH" and e["outcome"] == "MISMATCH_DISCARDED" and e["event_id"] == "evt-0007"
               for e in evs)
    p = agent.store.get_decision(SID, "evt-0007")["payload"]
    assert p["as_of"] == sessions[RACE_EVENT]["as_of"] and p["target_date"] == sessions[RACE_EVENT]["next_session"]
    raw = json.loads((Path(agent.settings.evidence_path) / "snapshots" / SID / "evt-0007.json").read_text())
    assert raw["event_id"] == "evt-0007" and p["data_sha256"] == canonical_sha256(raw["bars"])
    assert len(mock.get("/admin/state").json()["predictions"]) == RACE_EVENT


# --------------------------------------------------------------------- (e) real drift -> retrain
async def test_vol_shock_triggers_retrain_and_gate(tmp_path, mock, champion_dir):
    mock.reset(scenario="vol_shock", events=11)  # shock from event 10
    agent = _agent(tmp_path, mock, champion_dir)
    task = await _start(agent)
    await _run_events(mock, agent, 11)
    await wait_for(lambda: agent._retrain_task is not None and agent._retrain_task.done(), what="retrain")
    await wait_for(lambda: agent.store.count_pending_evidence() == 0, what="evidence drained")
    await _stop(agent, task)
    evs = _events(agent)
    dc = [e for e in evs if e["action"] == "DRIFT_CHECK" and e["outcome"] == "DETECTED"]
    assert dc and dc[0]["event_id"] in ("evt-0010", "evt-0011")
    acts = [e["action"] for e in evs if e["event_id"] == dc[0]["event_id"]]
    i = acts.index("RETRAIN_REQUESTED")
    assert acts[i:i + 3] == ["RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK"]
    assert acts[i + 3] in ("PROMOTE", "REJECT")
    rr = next(e for e in evs if e["action"] == "RETRAIN_REQUESTED")
    assert rr["outcome"] == "STARTED" and rr["details"]["trigger_evidence_id"]
    tr = next(e for e in evs if e["action"] == "TRAIN" and e["event_id"])
    assert tr["details"]["data_version"] and tr["details"]["label_cutoff"]
    central = {e["payload"]["action"] for e in mock.get("/admin/state").json()["evidence"]}
    assert {"RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK"} <= central
    assert agent.store.get_decision(SID, "evt-0010")["payload"]["drift_detected"] is True


# --------------------------------------------------------------------- (f) gate pass / fail
def _forced_drift(trigger_index=1):
    def fake(history, trained_through, settled, last_alert_event_index, event_index):
        hit = event_index == trigger_index
        return DriftResult(detected=hit, actionable=hit, statistics={"forced": {"value": 1.0, "triggered": hit,
                           "insufficient": False}}, thresholds={"forced": 0.5},
                           window={"event_index": event_index}, reasons=["forced"] if hit else [])
    return fake


def _gate(passed):
    def fake(candidate, incumbent, history, holdout=None):
        return GateResult(passed=passed, criteria={"forced": passed}, candidate={"brier": 0.2},
                          incumbent={"brier": 0.21}, baseline={"brier": 0.25},
                          reasons=[] if passed else ["forced failure"])
    return fake


@pytest.mark.parametrize("passed", [False, True])
async def test_gate_decides_serving_model(tmp_path, mock, champion_dir, monkeypatch, passed):
    monkeypatch.setattr(agent_mod, "check_drift", _forced_drift(1))
    monkeypatch.setattr(agent_mod, "quality_gate", _gate(passed))
    monkeypatch.setattr(policy, "RETRAIN_MIN_NEW_LABELS", 1)
    agent = _agent(tmp_path, mock, champion_dir)
    task = await _start(agent)
    old = agent.serving.version

    async def wait_retrain(k):
        if k == 1:
            await wait_for(lambda: agent._retrain_task is not None and agent._retrain_task.done())
    await _run_events(mock, agent, 3, after_event=wait_retrain)
    await _stop(agent, task)
    evs = _events(agent)
    p1 = agent.store.get_decision(SID, "evt-0001")["payload"]
    pred1 = next(e for e in evs if e["action"] == "PREDICT" and e["event_id"] == "evt-0001")
    # (b) an active drift alert raises the effective weight to DRIFT_SHRINK_WEIGHT
    assert pred1["details"]["blend_weight"] == max(policy.BASE_BLEND_WEIGHT, policy.DRIFT_SHRINK_WEIGHT)
    assert pred1["details"]["drift_shrink_applied"] is True and p1["drift_detected"] is True
    assert p1["probability_up"] == pred1["details"]["p_final"]
    later = [agent.store.get_decision(SID, "evt-%04d" % k)["payload"] for k in (2, 3)]
    if passed:
        prom = next(e for e in evs if e["action"] == "PROMOTE" and e["event_id"] == "evt-0001")
        assert prom["details"]["old_version"] == old and prom["details"]["serving_verified"] is True
        new = prom["details"]["new_version"]
        assert new != old and agent.serving.version == new
        assert all(p["model_version"] == new for p in later)
        assert (ModelRegistry(tmp_path / "models").current() or {})["champion"] == new
        assert next(e for e in evs if e["action"] == "PREDICT" and e["event_id"] == "evt-0002")[
            "details"]["blend_weight"] == policy.BASE_BLEND_WEIGHT  # alert cleared by promotion
    else:
        assert any(e["action"] == "REJECT" for e in evs) and not any(
            e["action"] == "PROMOTE" and e["event_id"] for e in evs)
        assert agent.serving.version == old and all(p["model_version"] == old for p in later)


# --------------------------------------------------------------------- (g) blocked -> resume
async def test_insufficient_labels_blocks_then_resumes(tmp_path, mock, champion_dir, monkeypatch):
    mock.reset(events=6)
    monkeypatch.setattr(agent_mod, "check_drift", _forced_drift(1))
    agent = _agent(tmp_path, mock, champion_dir)
    task = await _start(agent)
    await _run_events(mock, agent, policy.RETRAIN_MIN_NEW_LABELS)
    await wait_for(lambda: agent._retrain_task is not None and agent._retrain_task.done(), what="retrain")
    await _stop(agent, task)
    rr = [e for e in _events(agent) if e["action"] == "RETRAIN_REQUESTED"]
    assert rr[0]["outcome"] == "BLOCKED" and rr[0]["event_id"] == "evt-0001"
    assert rr[0]["details"]["new_labels"] == 1 and rr[0]["details"]["min_new_labels"] == policy.RETRAIN_MIN_NEW_LABELS
    started = [e for e in rr if e["outcome"] == "STARTED"]
    assert started and started[0]["details"]["resumed"] is True
    assert started[0]["event_id"] == "evt-%04d" % policy.RETRAIN_MIN_NEW_LABELS
    assert started[0]["details"]["trigger_evidence_id"] == rr[0]["details"]["trigger_evidence_id"]
    assert any(e["action"] == "TRAIN" and e["event_id"] for e in _events(agent))
    assert not agent.store.get("retrain_pending")


# --------------------------------------------------------------------- (h) config error
async def test_replay_without_credentials_is_config_error(tmp_path):
    from nvda.api import create_app

    settings = _settings(tmp_path, MARKET_API_TOKEN=None, SESSION_ID=None)
    agent = Agent.from_settings(settings)
    task = asyncio.create_task(agent.run())
    await wait_for(lambda: agent.state == "CONFIG_ERROR")
    assert not agent.is_ready() and "MARKET_API_TOKEN" in agent.config_error and agent.client is None
    await _stop(agent, task)
    with TestClient(create_app(settings)) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 503
        assert c.get("/agent/status").json()["state"] == "CONFIG_ERROR"


# --------------------------------------------------------------------- (i) offline
async def test_offline_makes_one_local_prediction_without_http(tmp_path, champion_dir, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("offline mode must not construct a MarketClient")
    monkeypatch.setattr(agent_mod, "MarketClient", boom)
    shutil.copytree(champion_dir, tmp_path / "models")
    settings = _settings(tmp_path, DATA_MODE="offline", MARKET_API_URL=None, MARKET_API_TOKEN=None,
                         SESSION_ID=None)
    for _ in range(2):  # restart: still exactly one local prediction
        agent = Agent.from_settings(settings)
        task = asyncio.create_task(agent.run())
        await wait_for(lambda: agent.state == "OFFLINE_READY", what="OFFLINE_READY")
        await _stop(agent, task)
    recs = _preds(agent)
    assert len(recs) == 1
    r = recs[0]
    assert r["http_status"] is None and r["receipt"] is None and r["error"] == "offline: not submitted"
    p = r["payload"]
    assert p["as_of"] == load_dataset(DATASET)["date"].iloc[-1] and p["status"] == "PREDICTED"
    assert 0 <= p["probability_up"] <= 1 and p["session_id"] == "offline"
    assert agent.client is None and agent.is_ready() and agent.latest_payload == p
    assert not (Path(settings.evidence_path) / "agent_receipts.jsonl").exists()
    assert agent.store.count_pending_evidence() == 0


# --------------------------------------------------------------------- fetch failure -> abstention
async def test_bars_unavailable_before_deadline_abstains(tmp_path, mock, champion_dir):
    mock.reset(window_seconds=5)
    agent = _agent(tmp_path, mock, champion_dir)
    task = await _start(agent)
    agent.client.get_bars = lambda limit=750: Result(503, {"error_code": "UNAVAILABLE"}, "HTTP 503", None)
    mock.post("/admin/advance")
    await wait_for(lambda: _decided(agent, 1), timeout=10, what="abstention accepted")
    await _stop(agent, task)
    d = agent.store.get_decision(SID, "evt-0001")
    p = d["payload"]
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA" and p["data_sha256"] is None
    assert d["status"] == "ACCEPTED"
    evs = _events(agent)
    assert any(e["action"] == "ERROR" and e["outcome"] == "FETCH_FAILED" for e in evs)
    ab = next(e for e in evs if e["action"] == "ABSTAIN")
    assert ab["details"]["reason"] == "bars unavailable before deadline"
    assert [r["attempt_no"] for r in _preds(agent)] == [1]


# --------------------------------------------------------------------- pipeline exception -> abstention
async def test_decision_exception_abstains_once(tmp_path, mock, champion_dir, monkeypatch):
    agent = _agent(tmp_path, mock, champion_dir)
    task = await _start(agent)

    def broken(*a, **k):
        raise RuntimeError("boom in decide")
    monkeypatch.setattr(agent, "_decide", broken)
    mock.post("/admin/advance")
    await wait_for(lambda: _decided(agent, 1), what="abstention accepted")
    await asyncio.sleep(0.2)  # more polls of the same OPEN event: no refetch, no second decision
    await _stop(agent, task)
    p = agent.store.get_decision(SID, "evt-0001")["payload"]
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "MODEL_UNAVAILABLE" and p["data_sha256"]
    evs = _events(agent)
    err = next(e for e in evs if e["action"] == "ERROR" and e["outcome"] == "DECISION_FAILED")
    assert "boom in decide" in err["details"]["error"]
    assert sum(1 for e in evs if e["action"] == "FETCH" and e["outcome"] == "OK") == 1
    assert len(_preds(agent)) == 1 and len(mock.get("/admin/state").json()["predictions"]) == 1


# --------------------------------------------------------------------- permanent baseline blend
def _expected_p(d):
    w = d["blend_weight"]
    p = (1 - w) * d["p_model"] + w * d["p_baseline"]
    return round(min(max(p, policy.PROB_CLIP[0]), policy.PROB_CLIP[1]), 6)


async def test_blend_applied_without_drift_and_matches_payload(tmp_path, mock, champion_dir, monkeypatch):
    monkeypatch.setattr(agent_mod, "check_drift", _forced_drift(trigger_index=-1))  # never detected
    agent = _agent(tmp_path, mock, champion_dir)
    task = await _start(agent)
    await _run_events(mock, agent, 2)
    await _stop(agent, task)
    preds = [e for e in _events(agent) if e["action"] == "PREDICT"]
    assert len(preds) == 2
    for e in preds:
        d = e["details"]
        assert d["model_kind"] == "champion" and d["drift_shrink_applied"] is False
        assert d["blend_weight"] == policy.BASE_BLEND_WEIGHT  # (a) always-on blend
        assert abs(d["p_final"] - _expected_p(d)) <= 1e-6
        p = agent.store.get_decision(SID, e["event_id"])["payload"]
        assert p["probability_up"] == d["p_final"]  # (d) payload == trace
        assert p["direction"] == ("UP" if d["p_final"] > 0.5 else "DOWN")


async def test_baseline_fallback_is_not_double_blended(tmp_path, mock, monkeypatch):
    from nvda.train import InsufficientDataError

    def no_train(*a, **k):
        raise InsufficientDataError("forced: no bootstrap model")
    monkeypatch.setattr(agent_mod, "train_candidate", no_train)
    agent = _agent(tmp_path, mock)  # empty models dir -> serving baseline-fallback
    task = await _start(agent)
    assert agent.serving.kind == "baseline-fallback"
    await _run_events(mock, agent, 1)
    await _stop(agent, task)
    d = next(e for e in _events(agent) if e["action"] == "PREDICT")["details"]
    assert d["model_kind"] == "baseline-fallback" and d["blend_weight"] == 0.0  # (c)
    assert d["p_final"] == round(d["p_model"], 6)
    assert agent.store.get_decision(SID, "evt-0001")["payload"]["probability_up"] == d["p_final"]


def test_blend_weight_rules():
    assert blend_weight("champion", 0.55, False) == (policy.BASE_BLEND_WEIGHT, False)
    assert blend_weight("previous", 0.55, True) == (max(policy.BASE_BLEND_WEIGHT, policy.DRIFT_SHRINK_WEIGHT),
                                                    policy.DRIFT_SHRINK_WEIGHT > policy.BASE_BLEND_WEIGHT)
    assert blend_weight("baseline-fallback", 0.55, True) == (0.0, False)
    assert blend_weight("champion", None, True) == (0.0, False)
