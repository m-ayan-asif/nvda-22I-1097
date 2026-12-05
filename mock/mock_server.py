"""Faithful local mock of the instructor market/replay API (contract v1 + v2 evidence).

Run:  uv run uvicorn mock.mock_server:app --port 9000

Environment:
  MOCK_TOKEN (test-token), MOCK_ROLL_NO (22I-1097), MOCK_SESSION_ID (demo-01),
  MOCK_DATASET (data/nvda.csv; falls back to ../all_stocks_5yr.csv filtered to NVDA),
  MOCK_EVENTS (30), MOCK_WINDOW_SECONDS (90), MOCK_POLL_SECONDS (5),
  MOCK_AUTO_SECONDS (0 = manual), MOCK_SCENARIO (clean; comma list of
  clean,malformed,repair,vol_shock,volume_shock,flaky,race), MOCK_SEED (1097).
  Standard names are honoured as fallbacks: MARKET_API_TOKEN, ROLL_NO, SESSION_ID, DATASET_PATH.

Admin (no auth): POST /admin/advance, POST /admin/reset (optional JSON overrides),
GET /admin/state.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import random
import re
import threading
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.responses import JSONResponse

REPO_ROOT = Path(__file__).resolve().parent.parent
FALLBACK_CSV = REPO_ROOT.parent / "all_stocks_5yr.csv"
MAX_EVIDENCE_BYTES = 64 * 1024
SHOCK_FROM_EVENT = 10

# Fault injection schedule (1-based event index -> fault on the as_of bar)
MALFORMED_EVENTS = {
    3: "null_close", 6: "duplicate_date", 9: "negative_volume", 12: "high_lt_low",
    14: "string_close", 16: "float_volume", 18: "missing_key", 20: "bad_date",
}
# Repair: at event k an earlier bar (3rd from the end) is corrupted; repaired at k+1
REPAIR_EVENTS = {5, 15, 25}
# Silent correction: at event k+1 (6, 16, 26) the bar 5th from the end gets a different but
# valid close (within low/high); the correction persists in every later snapshot.
SILENT_CORRECTION_EVENTS = {k + 1 for k in REPAIR_EVENTS}
SILENT_OFFSET = 5
# Race: first /v1/bars call during this event returns the NEXT event's snapshot
RACE_EVENT = 7

REASON_CODES = {"OK", "INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}
ABSTAIN_CODES = REASON_CODES - {"OK"}
ACTIONS = {
    "FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
    "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR",
}
PRED_KEYS = {
    "schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date",
    "status", "direction", "probability_up", "model_version", "model_sha256", "trained_through",
    "data_sha256", "drift_detected", "reason_code",
}
EVIDENCE_KEYS = {
    "schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc",
    "action", "outcome", "model_version", "details",
}
HEX64 = re.compile(r"^[0-9a-f]{64}$")
RFC3339_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|\+00:00)$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(ts: datetime | None) -> str | None:
    return None if ts is None else ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _err(status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error_code": code, "message": message}, status_code=status, headers=headers)


class ContractError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


# --------------------------------------------------------------------------- data


def _env(*names: str, default: str) -> str:
    for n in names:
        v = os.getenv(n)
        if v:
            return v
    return default


def _resolve_dataset(path: str | None) -> Path:
    candidates = [path, os.getenv("MOCK_DATASET"), os.getenv("DATASET_PATH"), "data/nvda.csv"]
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        for q in ([p] if p.is_absolute() else [Path.cwd() / p, REPO_ROOT / p]):
            if q.exists():
                return q
    return FALLBACK_CSV


def load_history(path: str | None = None) -> pd.DataFrame:
    p = _resolve_dataset(path)
    df = pd.read_csv(p)
    df.columns = [c.strip().lower() for c in df.columns]
    if "name" in df.columns:
        df = df[df["name"] == "NVDA"]
    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)
    df["volume"] = df["volume"].astype("int64")
    return df


def business_days_after(last: str, n: int) -> list[str]:
    d = date.fromisoformat(last)
    out: list[str] = []
    while len(out) < n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            out.append(d.isoformat())
    return out


def generate_future(hist: pd.DataFrame, n_rows: int, scenarios: set[str], seed: int) -> list[dict]:
    """Bootstrap historical NVDA daily structure (close log-return, gap, range, volume)."""
    rng = np.random.default_rng(seed)
    c = hist["close"].to_numpy(float)
    o = hist["open"].to_numpy(float)[1:]
    h = hist["high"].to_numpy(float)[1:]
    lo = hist["low"].to_numpy(float)[1:]
    vol = hist["volume"].astype(float)
    # relative volume (vs trailing 20-session mean) so bootstrapped levels match recent history
    v = (vol / vol.rolling(20, min_periods=1).mean().shift(1).bfill()).to_numpy(float)[1:]
    vol_level = float(vol.iloc[-20:].mean())
    prev_c, cur_c = c[:-1], c[1:]
    r = np.log(cur_c / prev_c)
    gap = np.log(o / prev_c)
    up_wick = np.log(h / np.maximum(o, cur_c))
    dn_wick = np.log(np.minimum(o, cur_c) / lo)
    dates = business_days_after(hist["date"].iloc[-1], n_rows)
    rows: list[dict] = []
    last_close = float(c[-1])
    for k, d in enumerate(dates, start=1):  # row k is the as_of bar of event k
        i = int(rng.integers(0, len(r)))
        ri, gi, ui, di, vi = r[i], gap[i], up_wick[i], dn_wick[i], v[i]
        if "vol_shock" in scenarios and k >= SHOCK_FROM_EVENT:
            ri, gi, ui, di = ri * 3, gi * 3, ui * 3, di * 3
        vi = vi * vol_level
        if "volume_shock" in scenarios and k >= SHOCK_FROM_EVENT:
            vi = vi * 5
        op = last_close * math.exp(gi)
        cl = last_close * math.exp(ri)
        hi = max(op, cl) * math.exp(max(ui, 0.0))
        lw = min(op, cl) * math.exp(-max(di, 0.0))
        op, cl = round(op, 2), round(cl, 2)
        hi = max(round(hi, 2), op, cl)
        lw = min(round(lw, 2), op, cl)
        rows.append({"date": d, "open": op, "high": hi, "low": lw, "close": cl, "volume": int(vi)})
        last_close = cl
    return rows


# --------------------------------------------------------------------------- state


class MockState:
    def __init__(self, **overrides: Any):
        self.lock = threading.RLock()
        self.reset(**overrides)

    def reset(self, **ov: Any) -> None:
        with self.lock:
            env = os.getenv
            self.token = ov.get("token", _env("MOCK_TOKEN", "MARKET_API_TOKEN", default="test-token"))
            self.roll_no = ov.get("roll_no", _env("MOCK_ROLL_NO", "ROLL_NO", default="22I-1097"))
            self.session_id = ov.get("session_id", _env("MOCK_SESSION_ID", "SESSION_ID", default="demo-01"))
            self.n_events = int(ov.get("events", env("MOCK_EVENTS", "30")))
            self.window = float(ov.get("window_seconds", env("MOCK_WINDOW_SECONDS", "90")))
            self.poll_seconds = int(ov.get("poll_seconds", env("MOCK_POLL_SECONDS", "5")))
            self.auto_seconds = float(ov.get("auto_seconds", env("MOCK_AUTO_SECONDS", "0") or 0))
            self.seed = int(ov.get("seed", env("MOCK_SEED", "1097")))
            sc = ov.get("scenario", env("MOCK_SCENARIO", "clean"))
            self.scenarios = {s.strip() for s in str(sc).split(",") if s.strip()} or {"clean"}
            self.flaky_rate = float(ov.get("flaky_rate", 0.2))
            self.history = load_history(ov.get("dataset"))
            self.hist_rows = self.history.to_dict("records")
            self.future = generate_future(self.history, self.n_events + 1, self.scenarios, self.seed)
            self.phase = "WAITING"
            self.k = 0  # current event index (1..n_events)
            self.deadline: datetime | None = None
            self.finished_at: datetime | None = None
            self.predictions: dict[tuple, dict] = {}  # (session, roll, event) -> {payload, receipt}
            self.evidence: dict[tuple, dict] = {}  # (session, roll, evidence_id) -> {payload, receipt}
            self.flaky_rng = random.Random(self.seed)
            self.request_log: list[dict] = []
            self.race_served = False

    # -- phase machine
    def refresh(self) -> None:
        if self.phase == "OPEN" and self.deadline and _now() > self.deadline:
            self.phase = "CLOSED"

    def advance(self) -> dict:
        with self.lock:
            self.refresh()
            if self.phase == "OPEN":
                self.phase = "CLOSED"
            elif self.phase in ("WAITING", "CLOSED"):
                if self.k >= self.n_events:
                    self.phase = "FINISHED"
                    self.deadline = None
                    self.finished_at = _now()
                else:
                    self.k += 1
                    self.phase = "OPEN"
                    self.deadline = _now() + timedelta(seconds=self.window)
            return self.session()

    def event_id(self, k: int | None = None) -> str:
        return "evt-%04d" % (self.k if k is None else k)

    def as_of(self) -> str | None:
        if self.phase == "WAITING":
            return None
        if self.phase == "FINISHED":
            return self.future[self.n_events]["date"]
        return self.future[self.k - 1]["date"]

    def evidence_deadline(self) -> datetime | None:
        return self.finished_at + timedelta(minutes=10) if self.finished_at else None

    def session(self) -> dict:
        with self.lock:
            self.refresh()
            live = self.phase in ("OPEN", "CLOSED")
            return {
                "session_id": self.session_id,
                "symbol": "NVDA",
                "mode": "REPLAY",
                "phase": self.phase,
                "as_of": self.as_of(),
                "next_session": self.future[self.k]["date"] if live else None,
                "event_id": self.event_id() if live else None,
                "deadline_utc": _iso(self.deadline) if live else None,
                "poll_seconds": self.poll_seconds,
                "evidence_deadline_utc": _iso(self.evidence_deadline()),
            }

    # -- snapshot
    def snapshot(self, limit: int) -> dict:
        with self.lock:
            self.refresh()
            if self.phase == "WAITING":
                rows = [dict(r) for r in self.hist_rows]
            else:
                n_future = self.n_events + 1 if self.phase == "FINISHED" else self.k
                rows = [dict(r) for r in self.hist_rows] + [dict(r) for r in self.future[:n_future]]
                k = self.k
                as_of, ev = self.as_of(), self.event_id() if self.phase != "FINISHED" else None
                if ("race" in self.scenarios and self.phase == "OPEN" and k == RACE_EVENT
                        and k < self.n_events and not self.race_served):
                    self.race_served = True
                    k += 1
                    rows.append(dict(self.future[k - 1]))
                    as_of, ev = self.future[k - 1]["date"], self.event_id(k)
                rows = self._silent_corrections(rows, k if self.phase != "FINISHED" else 10**9)
                if self.phase != "FINISHED":
                    rows = self._inject(rows, k)
                return {"session_id": self.session_id, "event_id": ev, "as_of": as_of,
                        "bars": rows[-limit:]}
            return {"session_id": self.session_id, "event_id": None, "as_of": None,
                    "bars": rows[-limit:]}

    def _silent_corrections(self, rows: list[dict], k: int) -> list[dict]:
        if "repair" not in self.scenarios:
            return rows
        n_hist = len(self.hist_rows)
        for j in sorted(SILENT_CORRECTION_EVENTS):
            if j > k or j > self.n_events:
                continue
            idx = n_hist + j - SILENT_OFFSET  # as_of bar of event j is rows[n_hist + j - 1]
            r = rows[idx]
            new = round(r["low"] + 0.25 * (r["high"] - r["low"]), 2)
            if new == r["close"]:
                new = round(r["low"] + 0.75 * (r["high"] - r["low"]), 2)
            r["close"] = new
        return rows

    def _inject(self, rows: list[dict], k: int) -> list[dict]:
        if "malformed" in self.scenarios and k in MALFORMED_EVENTS:
            fault, last = MALFORMED_EVENTS[k], rows[-1]
            if fault == "null_close":
                last["close"] = None
            elif fault == "duplicate_date":
                dup = dict(last)
                dup["close"] = round(last["close"] * 1.01, 2)
                dup["high"] = max(dup["high"], dup["close"])
                rows.append(dup)
            elif fault == "negative_volume":
                last["volume"] = -abs(int(last["volume"]) or 1)
            elif fault == "high_lt_low":
                last["high"], last["low"] = last["low"] - 1.0, last["high"] + 1.0
            elif fault == "string_close":
                last["close"] = str(last["close"])
            elif fault == "float_volume":
                last["volume"] = 1.5
            elif fault == "missing_key":
                del last["volume"]
            elif fault == "bad_date":
                last["date"] = last["date"][:8] + "32"
        if "repair" in self.scenarios and k in REPAIR_EVENTS and len(rows) >= 3:
            bad = rows[-3]
            bad["close"] = round(bad["high"] * 1.25, 2)  # close above high, wrong value
        return rows

    def visible_event_ids(self) -> set[str]:
        upto = self.n_events if self.phase == "FINISHED" else self.k
        return {self.event_id(i) for i in range(1, upto + 1)}


class _LazyState:
    """Proxy that builds MockState (and loads the CSV) on first use, never at import."""

    _inst: MockState | None = None
    _guard = threading.Lock()

    def get(self) -> MockState:
        if _LazyState._inst is None:
            with _LazyState._guard:
                if _LazyState._inst is None:
                    _LazyState._inst = MockState()
        return _LazyState._inst

    def __getattr__(self, name: str) -> Any:
        return getattr(self.get(), name)


STATE = _LazyState()


def _receipt() -> dict:
    return {"receipt_id": uuid.uuid4().hex, "accepted_at": _iso(_now()), "status": "ACCEPTED"}


# --------------------------------------------------------------------------- validation


def _is_date(v: Any) -> bool:
    if not isinstance(v, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return False
    try:
        date.fromisoformat(v)
        return True
    except ValueError:
        return False


def _bad(msg: str, code: str = "INVALID_PAYLOAD") -> ContractError:
    return ContractError(422, code, msg)


def validate_prediction(p: Any) -> None:
    if not isinstance(p, dict):
        raise _bad("payload must be a JSON object")
    missing, extra = PRED_KEYS - p.keys(), p.keys() - PRED_KEYS
    if missing:
        raise _bad(f"missing keys: {sorted(missing)}")
    if extra:
        raise _bad(f"unknown keys: {sorted(extra)}")
    if p["schema_version"] != "1.0":
        raise _bad("schema_version must be '1.0'")
    for k in ("roll_no", "session_id", "event_id"):
        if not isinstance(p[k], str) or not p[k]:
            raise _bad(f"{k} must be a nonempty string")
    if p["symbol"] != "NVDA":
        raise _bad("symbol must be 'NVDA'")
    for k in ("as_of", "target_date"):
        if not _is_date(p[k]):
            raise _bad(f"{k} must be YYYY-MM-DD")
    if not isinstance(p["drift_detected"], bool):
        raise _bad("drift_detected must be boolean")
    if p["reason_code"] not in REASON_CODES:
        raise _bad(f"reason_code must be one of {sorted(REASON_CODES)}")
    tt = p["trained_through"]
    if tt is not None and not _is_date(tt):
        raise _bad("trained_through must be YYYY-MM-DD or null")
    if tt is not None and tt > p["as_of"]:
        raise _bad("trained_through must not exceed as_of")
    for k in ("model_sha256", "data_sha256"):
        if p[k] is not None and (not isinstance(p[k], str) or not HEX64.match(p[k])):
            raise _bad(f"{k} must be 64 lowercase hex chars or null")
    mv = p["model_version"]
    if mv is not None and (not isinstance(mv, str) or not mv):
        raise _bad("model_version must be nonempty string or null")
    status = p["status"]
    if status == "PREDICTED":
        prob = p["probability_up"]
        if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not math.isfinite(prob) \
                or not 0.0 <= prob <= 1.0:
            raise _bad("probability_up must be a finite number in [0,1]")
        expected = "UP" if prob > 0.5 else "DOWN"
        if p["direction"] != expected:
            raise _bad(f"direction must be {expected} for probability_up={prob}")
        if mv is None or p["model_sha256"] is None or tt is None:
            raise _bad("PREDICTED requires model_version, model_sha256 and trained_through")
        if p["data_sha256"] is None:
            raise _bad("data_sha256 may be null only for INVALID_DATA abstentions")
        if p["reason_code"] != "OK":
            raise _bad("PREDICTED requires reason_code 'OK'")
    elif status == "ABSTAINED":
        if p["direction"] is not None or p["probability_up"] is not None:
            raise _bad("ABSTAINED requires null direction and probability_up")
        if p["reason_code"] not in ABSTAIN_CODES:
            raise _bad("ABSTAINED requires an abstention reason_code")
        if p["data_sha256"] is None and p["reason_code"] != "INVALID_DATA":
            raise _bad("data_sha256 may be null only for INVALID_DATA abstentions")
    else:
        raise _bad("status must be PREDICTED or ABSTAINED (MISSED is server-side only)")


def validate_evidence(e: Any) -> None:
    if not isinstance(e, dict):
        raise _bad("payload must be a JSON object")
    missing, extra = EVIDENCE_KEYS - e.keys(), e.keys() - EVIDENCE_KEYS
    if missing:
        raise _bad(f"missing keys: {sorted(missing)}")
    if extra:
        raise _bad(f"unknown keys: {sorted(extra)}")
    if e["schema_version"] != "1.0":
        raise _bad("schema_version must be '1.0'")
    for k in ("roll_no", "session_id"):
        if not isinstance(e[k], str) or not e[k]:
            raise _bad(f"{k} must be a nonempty string")
    if e["event_id"] is not None and (not isinstance(e["event_id"], str) or not e["event_id"]):
        raise _bad("event_id must be a nonempty string or null")
    eid = e["evidence_id"]
    if not isinstance(eid, str) or not eid or len(eid) > 128:
        raise _bad("evidence_id must be a nonempty string of at most 128 characters")
    ts = e["timestamp_utc"]
    if not isinstance(ts, str) or not RFC3339_UTC.match(ts):
        raise _bad("timestamp_utc must be RFC3339 UTC")
    try:
        datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        raise _bad("timestamp_utc must be RFC3339 UTC") from None
    if e["action"] not in ACTIONS:
        raise _bad(f"action must be one of {sorted(ACTIONS)}")
    if not isinstance(e["outcome"], str) or not e["outcome"]:
        raise _bad("outcome must be a nonempty string")
    if e["model_version"] is not None and not isinstance(e["model_version"], str):
        raise _bad("model_version must be string or null")
    if not isinstance(e["details"], dict):
        raise _bad("details must be a JSON object")


# --------------------------------------------------------------------------- app


async def _auto_loop() -> None:
    while True:
        secs = STATE.auto_seconds
        await asyncio.sleep(secs if secs > 0 else 1.0)
        if secs > 0 and STATE.phase != "FINISHED":
            STATE.advance()


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    STATE.get()  # load data at startup, not import
    task = asyncio.create_task(_auto_loop())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="NVDA instructor API mock", lifespan=lifespan)


@app.exception_handler(ContractError)
async def _contract_error(_req: Request, exc: ContractError):
    return _err(exc.status, exc.code, exc.message)


@app.exception_handler(RequestValidationError)
async def _validation_error(_req: Request, exc: RequestValidationError):
    return _err(422, "INVALID_REQUEST", str(exc.errors())[:500])


@app.exception_handler(StarletteHTTPException)
async def _http_error(_req: Request, exc: StarletteHTTPException):
    return _err(exc.status_code, "HTTP_%d" % exc.status_code, str(exc.detail),
                getattr(exc, "headers", None))


@app.middleware("http")
async def _flaky_and_auth(request: Request, call_next):
    path = request.url.path
    if path.startswith("/v1/"):
        STATE.request_log.append({"ts": _iso(_now()), "method": request.method, "path": path})
        if "flaky" in STATE.scenarios:
            with STATE.lock:
                roll = STATE.flaky_rng.random()
            if roll < STATE.flaky_rate / 2:
                return _err(503, "UNAVAILABLE", "temporary unavailability", {"Retry-After": "1"})
            if roll < STATE.flaky_rate:
                return _err(429, "RATE_LIMITED", "rate limited", {"Retry-After": "1"})
        auth = request.headers.get("authorization", "")
        if auth != f"Bearer {STATE.token}":
            return _err(401, "UNAUTHORIZED", "invalid or missing bearer token")
    return await call_next(request)


@app.get("/v1/session")
def get_session():
    return STATE.session()


@app.get("/v1/bars")
def get_bars(limit: int = 750):
    if not 1 <= limit <= 1500:
        raise _bad("limit must be between 1 and 1500", "INVALID_LIMIT")
    return STATE.snapshot(limit)


async def _read_json(request: Request, max_bytes: int | None = None) -> Any:
    raw = await request.body()
    if max_bytes is not None and len(raw) > max_bytes:
        raise ContractError(413, "PAYLOAD_TOO_LARGE", f"request body exceeds {max_bytes} bytes")
    try:
        return json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except (ValueError, UnicodeDecodeError):
        raise _bad("body must be valid JSON (no NaN/Infinity)", "INVALID_JSON") from None


def _check_identity(p: dict) -> None:
    if p["roll_no"] != STATE.roll_no:
        raise ContractError(403, "IDENTITY_MISMATCH", "roll_no does not match credentials")
    if p["session_id"] != STATE.session_id:
        raise ContractError(403, "SESSION_MISMATCH", "session_id does not match current session")


@app.post("/v1/predictions")
async def post_prediction(request: Request):
    p = await _read_json(request)
    validate_prediction(p)
    _check_identity(p)
    with STATE.lock:
        STATE.refresh()
        key = (p["session_id"], p["roll_no"], p["event_id"])
        prior = STATE.predictions.get(key)
        if prior is not None:
            if prior["payload"] == p:
                return JSONResponse(prior["receipt"], status_code=200)
            raise ContractError(409, "CONFLICT", "a different record was already accepted for this event")
        if STATE.phase != "OPEN" or p["event_id"] != STATE.event_id():
            raise ContractError(409, "EVENT_CLOSED", "event is not open (closed, stale or unknown)")
        if _now() > STATE.deadline:
            raise ContractError(409, "DEADLINE_PASSED", "submission deadline has passed")
        sess = STATE.session()
        if p["as_of"] != sess["as_of"] or p["target_date"] != sess["next_session"]:
            raise _bad("as_of/target_date do not match the open event", "INVALID_DATES")
        receipt = _receipt()
        STATE.predictions[key] = {"payload": p, "receipt": receipt}
        return JSONResponse(receipt, status_code=201)


@app.post("/v1/agent-events")
async def post_agent_event(request: Request):
    e = await _read_json(request, MAX_EVIDENCE_BYTES)
    validate_evidence(e)
    _check_identity(e)
    with STATE.lock:
        STATE.refresh()
        key = (e["session_id"], e["roll_no"], e["evidence_id"])
        prior = STATE.evidence.get(key)
        if prior is not None:
            if prior["payload"] == e:
                return JSONResponse(prior["receipt"], status_code=200)
            raise ContractError(409, "CONFLICT", "evidence_id reused with a different payload")
        if e["event_id"] is not None and e["event_id"] not in STATE.visible_event_ids():
            raise ContractError(409, "UNKNOWN_EVENT", "event_id has not been released")
        cutoff = STATE.evidence_deadline()
        if cutoff is not None and _now() > cutoff:
            raise ContractError(409, "EVIDENCE_CLOSED", "evidence cutoff has passed")
        receipt = _receipt()
        STATE.evidence[key] = {"payload": e, "receipt": receipt}
        return JSONResponse(receipt, status_code=201)


# --------------------------------------------------------------------------- admin


@app.post("/admin/advance")
def admin_advance():
    return STATE.advance()


@app.post("/admin/reset")
async def admin_reset(request: Request):
    raw = await request.body()
    overrides = json.loads(raw) if raw.strip() else {}
    STATE.reset(**overrides)
    return {"ok": True, "scenarios": sorted(STATE.scenarios), "session": STATE.session()}


@app.get("/admin/state")
def admin_state():
    with STATE.lock:
        return {
            "session": STATE.session(),
            "scenarios": sorted(STATE.scenarios),
            "n_events": STATE.n_events,
            "malformed_events": MALFORMED_EVENTS,
            "repair_events": sorted(REPAIR_EVENTS),
            "silent_correction_events": sorted(SILENT_CORRECTION_EVENTS),
            "race_event": RACE_EVENT,
            "predictions": [v for v in STATE.predictions.values()],
            "evidence": [v for v in STATE.evidence.values()],
            "request_count": len(STATE.request_log),
        }
