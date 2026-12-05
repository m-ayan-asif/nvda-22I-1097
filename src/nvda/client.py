"""HTTP client for the instructor market API (contract v1 + v2 evidence).

Synchronous (httpx.Client); call from async code via ``asyncio.to_thread``.
The bearer token is never included in errors or logs.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

NO_RETRY_STATUSES = {400, 401, 403, 404, 409, 413, 422}
DEADLINE_MARGIN_S = 2.0
MAX_BACKOFF_S = 5.0


@dataclass
class Result:
    http_status: int | None
    body: dict | None
    error: str | None
    retry_after: float | None = None

    @property
    def ok(self) -> bool:
        return self.http_status in (200, 201)

    @property
    def retryable(self) -> bool:
        s = self.http_status
        if s is None:
            return True
        if s in NO_RETRY_STATUSES:
            return False
        return s == 429 or s >= 500


def serialize(payload: Any) -> bytes:
    """The single serialization used for POST bodies (stable across retries)."""
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


class MarketClient:
    def __init__(self, base_url: str, token: str, timeout: float = 10.0,
                 transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self._token = token or ""
        self._http = httpx.Client(timeout=timeout, transport=transport)

    def __repr__(self) -> str:
        return f"MarketClient(base_url={self.base_url!r}, token='***')"

    def close(self) -> None:
        self._http.close()

    def _redact(self, text: str) -> str:
        if self._token:
            text = text.replace(self._token, "***")
        return text

    def _request(self, method: str, path: str, *, params: dict | None = None,
                 content: bytes | Callable[[], bytes] | None = None) -> Result:
        headers = {"Accept": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        if content is not None:
            headers["Content-Type"] = "application/json"
        url = f"{self.base_url}/v1/{path.lstrip('/')}"
        try:
            if callable(content):
                content = content()
            resp = self._http.request(method, url, params=params, content=content, headers=headers)
        except httpx.HTTPError as exc:
            return Result(None, None, self._redact(f"transport error: {type(exc).__name__}: {exc}"), None)
        except Exception as exc:  # noqa: BLE001 - never let a client call crash the agent
            return Result(None, None, self._redact(f"client error: {type(exc).__name__}: {exc}"), None)
        body: dict | None
        try:
            parsed = resp.json()
            body = parsed if isinstance(parsed, dict) else {"_value": parsed}
        except ValueError:
            body = {"_raw": self._redact(resp.text[:500])} if resp.text else None
        error = None
        if not (200 <= resp.status_code < 300):
            code = (body or {}).get("error_code", "HTTP_ERROR")
            msg = (body or {}).get("message", "")
            error = self._redact(f"HTTP {resp.status_code} {code}: {msg}".strip())
        return Result(resp.status_code, body, error, _parse_retry_after(resp.headers.get("Retry-After")))

    # ------------------------------------------------------------- endpoints
    def get_session(self) -> Result:
        return self._request("GET", "session")

    def get_bars(self, limit: int = 750) -> Result:
        return self._request("GET", "bars", params={"limit": int(limit)})

    def post_prediction(self, payload: dict) -> Result:
        return self._request("POST", "predictions", content=lambda: serialize(payload))

    def post_agent_event(self, payload: dict) -> Result:
        return self._request("POST", "agent-events", content=lambda: serialize(payload))


def send_with_retry(
    fn: Callable[[], Result],
    deadline_utc: datetime | None,
    on_attempt: Callable[[int, Result], Any] | None = None,
    *,
    max_attempts: int | None = None,
    base_backoff: float = 0.5,
    sleep: Callable[[float], Any] = time.sleep,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Result:
    """Call ``fn`` until success or a non-retryable result.

    Retries transport errors / 429 / 5xx with exponential backoff (Retry-After
    honoured uncapped; own backoff capped at 5 s). Never retries 401/403/409/413/422. Stops when the
    next attempt could not start at least 2 s before ``deadline_utc``. Without a
    deadline, ``max_attempts`` defaults to 5. ``on_attempt(attempt_no, result)``
    is called after every attempt (1-based) for logging.
    """
    if max_attempts is None and deadline_utc is None:
        max_attempts = 5
    stop_at = None if deadline_utc is None else deadline_utc - timedelta(seconds=DEADLINE_MARGIN_S)
    attempt = 0
    while True:
        attempt += 1
        result = fn()
        if on_attempt is not None:
            try:
                on_attempt(attempt, result)
            except Exception:  # noqa: BLE001 - logging must not break submission
                pass
        if result.ok or not result.retryable:
            return result
        if max_attempts is not None and attempt >= max_attempts:
            return result
        wait = min(MAX_BACKOFF_S, base_backoff * (2 ** (attempt - 1)))
        if result.retry_after is not None:  # server-requested wait: no cap, deadline decides
            wait = max(wait, result.retry_after)
        if stop_at is not None:
            remaining = (stop_at - now()).total_seconds()
            if wait >= remaining:  # no time for another attempt before the margin
                return result
        sleep(wait)
