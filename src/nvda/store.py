"""Durable SQLite state store (WAL) shared by the agent loop and API.

One decision per (session_id, event_id) is enforced by a UNIQUE constraint and
``save_pending`` never overwrites an existing payload, so a restart cannot
change an already persisted/accepted decision.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd

from nvda.timeutil import utc_now_iso

HISTORY_COLUMNS = ["date", "open", "high", "low", "close", "volume"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    session_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    receipt_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT,
    UNIQUE(session_id, event_id)
);
CREATE TABLE IF NOT EXISTS history (
    date TEXT PRIMARY KEY,
    open REAL, high REAL, low REAL, close REAL, volume INTEGER
);
CREATE TABLE IF NOT EXISTS settled (
    session_id TEXT, event_id TEXT, as_of TEXT, target_date TEXT,
    probability_up REAL, label INTEGER, brier REAL,
    created_at TEXT,
    UNIQUE(session_id, event_id)
);
CREATE TABLE IF NOT EXISTS outbox (
    evidence_id TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL,
    receipt_json TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    status TEXT NOT NULL DEFAULT 'PENDING',
    created_at TEXT,
    UNIQUE(session_id, evidence_id)
);
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value_json TEXT
);
"""


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _loads(s: str | None) -> Any:
    return None if s is None else json.loads(s)


class StateStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _query(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    # ------------------------------------------------------------ decisions
    @staticmethod
    def _decision(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        return {
            "session_id": row["session_id"],
            "event_id": row["event_id"],
            "payload": _loads(row["payload_json"]),
            "status": row["status"],
            "receipt": _loads(row["receipt_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_decision(self, session_id: str, event_id: str) -> dict | None:
        rows = self._query(
            "SELECT * FROM decisions WHERE session_id=? AND event_id=?", (session_id, event_id))
        return self._decision(rows[0] if rows else None)

    def save_pending(self, session_id: str, event_id: str, payload: dict) -> dict:
        """Persist the exact envelope before sending. Never overwrites: if a
        decision already exists for the event, the ORIGINAL payload is returned
        and must be the one (re)sent."""
        with self._tx() as c:
            row = c.execute("SELECT payload_json FROM decisions WHERE session_id=? AND event_id=?",
                            (session_id, event_id)).fetchone()
            if row is not None:
                return json.loads(row["payload_json"])
            c.execute(
                "INSERT INTO decisions(session_id,event_id,payload_json,status,receipt_json,created_at)"
                " VALUES(?,?,?,?,NULL,?)",
                (session_id, event_id, _dumps(payload), "PENDING", utc_now_iso()))
            return json.loads(_dumps(payload))

    def attach_receipt(self, session_id: str, event_id: str, receipt: dict | None, status: str) -> None:
        with self._tx() as c:
            c.execute(
                "UPDATE decisions SET receipt_json=COALESCE(?, receipt_json), status=?, updated_at=?"
                " WHERE session_id=? AND event_id=?",
                (None if receipt is None else _dumps(receipt), status, utc_now_iso(), session_id, event_id))

    def list_decisions(self, session_id: str) -> list[dict]:
        rows = self._query("SELECT * FROM decisions WHERE session_id=? ORDER BY rowid", (session_id,))
        return [self._decision(r) for r in rows]

    def latest_decision(self) -> dict | None:
        rows = self._query("SELECT * FROM decisions ORDER BY rowid DESC LIMIT 1")
        return self._decision(rows[0] if rows else None)

    # ------------------------------------------------------------ history
    @staticmethod
    def _rows(df: pd.DataFrame) -> list[tuple]:
        out = []
        for r in df[HISTORY_COLUMNS].itertuples(index=False):
            out.append((str(r.date), float(r.open), float(r.high), float(r.low), float(r.close),
                        int(r.volume)))
        return out

    def upsert_history(self, df: pd.DataFrame) -> None:
        rows = self._rows(df)
        with self._tx() as c:
            c.executemany("INSERT OR REPLACE INTO history VALUES(?,?,?,?,?,?)", rows)

    def replace_history(self, df: pd.DataFrame) -> None:
        rows = self._rows(df)
        with self._tx() as c:
            c.execute("DELETE FROM history")
            c.executemany("INSERT INTO history VALUES(?,?,?,?,?,?)", rows)

    def load_history(self) -> pd.DataFrame:
        with self._lock:
            df = pd.read_sql_query("SELECT * FROM history ORDER BY date", self._conn)
        if df.empty:
            return pd.DataFrame({c: pd.Series(dtype="float64") for c in HISTORY_COLUMNS}).astype(
                {"date": "object", "volume": "int64"})
        df["volume"] = df["volume"].astype("int64")
        return df[HISTORY_COLUMNS].reset_index(drop=True)

    # ------------------------------------------------------------ settled labels
    def add_settled(self, session_id: str, event_id: str, as_of: str, target_date: str,
                    probability_up: float | None, label: int, brier: float | None) -> bool:
        """Idempotent per (session_id, event_id). Returns True if newly inserted."""
        with self._tx() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO settled VALUES(?,?,?,?,?,?,?,?)",
                (session_id, event_id, as_of, target_date, probability_up, int(label), brier, utc_now_iso()))
            return cur.rowcount > 0

    def list_settled(self, session_id: str | None = None) -> list[dict]:
        if session_id is None:
            rows = self._query("SELECT * FROM settled ORDER BY as_of, rowid")
        else:
            rows = self._query("SELECT * FROM settled WHERE session_id=? ORDER BY as_of, rowid", (session_id,))
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ evidence outbox
    def enqueue_evidence(self, evidence_id: str, session_id: str | None, payload: dict) -> dict:
        """Idempotent by (session_id, evidence_id); an existing row keeps its
        ORIGINAL payload (returned)."""
        session_id = session_id or ""
        with self._tx() as c:
            row = c.execute("SELECT payload_json FROM outbox WHERE session_id=? AND evidence_id=?",
                            (session_id, evidence_id)).fetchone()
            if row is not None:
                return json.loads(row["payload_json"])
            c.execute(
                "INSERT INTO outbox(evidence_id,session_id,payload_json,created_at) VALUES(?,?,?,?)",
                (evidence_id, session_id, _dumps(payload), utc_now_iso()))
            return json.loads(_dumps(payload))

    def pending_evidence(self, limit: int | None = None, session_id: str | None = None) -> list[dict]:
        sql, args = "SELECT * FROM outbox WHERE status='PENDING'", ()
        if session_id is not None:
            sql, args = sql + " AND session_id=?", (session_id,)
        sql += " ORDER BY rowid"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [self._outbox(r) for r in self._query(sql, args)]

    def list_evidence(self, session_id: str | None = None) -> list[dict]:
        if session_id is None:
            return [self._outbox(r) for r in self._query("SELECT * FROM outbox ORDER BY rowid")]
        return [self._outbox(r) for r in self._query(
            "SELECT * FROM outbox WHERE session_id=? ORDER BY rowid", (session_id,))]

    def get_evidence(self, session_id: str | None, evidence_id: str) -> dict | None:
        rows = self._query("SELECT * FROM outbox WHERE session_id=? AND evidence_id=?",
                           (session_id or "", evidence_id))
        return self._outbox(rows[0]) if rows else None

    @staticmethod
    def _outbox(r: sqlite3.Row) -> dict:
        return {
            "evidence_id": r["evidence_id"], "session_id": r["session_id"] or None,
            "payload": _loads(r["payload_json"]), "receipt": _loads(r["receipt_json"]),
            "attempts": r["attempts"], "last_error": r["last_error"], "status": r["status"],
        }

    def mark_evidence(self, evidence_id: str, receipt: dict | None, error: str | None,
                      final: bool = False, session_id: str | None = None) -> None:
        """receipt -> DELIVERED. error with final=True -> FAILED (no more retries);
        error with final=False -> stays PENDING (transient)."""
        if receipt is not None:
            status = "DELIVERED"
        elif final:
            status = "FAILED"
        else:
            status = "PENDING"
        sql = ("UPDATE outbox SET receipt_json=COALESCE(?, receipt_json), last_error=?, status=?,"
               " attempts=attempts+1 WHERE evidence_id=?")
        args: tuple = (None if receipt is None else _dumps(receipt), error, status, evidence_id)
        if session_id is not None:  # always pass it; None only for legacy single-session callers
            sql, args = sql + " AND session_id=?", args + (session_id,)
        with self._tx() as c:
            c.execute(sql, args)

    def count_pending_evidence(self) -> int:
        return int(self._query("SELECT COUNT(*) AS n FROM outbox WHERE status='PENDING'")[0]["n"])

    # ------------------------------------------------------------ kv
    def get(self, key: str, default: Any = None) -> Any:
        rows = self._query("SELECT value_json FROM kv WHERE key=?", (key,))
        return default if not rows else _loads(rows[0]["value_json"])

    def set(self, key: str, value: Any) -> None:
        with self._tx() as c:
            c.execute("INSERT OR REPLACE INTO kv VALUES(?,?)", (key, _dumps(value)))

    def incr(self, key: str) -> int:
        """Atomically increment an integer kv counter and return the new value."""
        with self._tx() as c:
            row = c.execute("SELECT value_json FROM kv WHERE key=?", (key,)).fetchone()
            n = (int(json.loads(row["value_json"])) if row else 0) + 1
            c.execute("INSERT OR REPLACE INTO kv VALUES(?,?)", (key, _dumps(n)))
            return n
