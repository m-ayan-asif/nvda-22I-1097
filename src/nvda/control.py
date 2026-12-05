"""Demo control plane for the hosted deployment.

The hosted app boots in offline mode. A reviewer opens ``/``, enters the
instructor market API (base URL, bearer token, session id) in a pop-up, and the
service validates the connection and switches the running agent to replay mode
-- no redeploy, no shell access. Nothing here changes decision logic: it only
supplies the same four connection values that ``.env`` supplies locally.

Security notes (see README "Hosted demo"):
* the token is never returned, logged or rendered; status/event views are scrubbed;
* the connection is persisted to ``EVIDENCE_PATH/runtime_config.json`` (mode 0600)
  so a container restart resumes the same session (idempotency is kept by the
  SQLite store: one decision per (session, event));
* once a replay session is running, a new start is refused (409) until it is
  stopped, so a second visitor cannot silently hijack a live run;
* optional ``CONTROL_KEY`` env: when set, start/stop require header ``X-Control-Key``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import httpx

from nvda.client import MarketClient
from nvda.config import Settings

log = logging.getLogger(__name__)

RUNTIME_FILE = "runtime_config.json"
_SESSION_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


class ControlError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ------------------------------------------------------------------ connection input
def validate_connection(url: str | None, token: str | None = None,
                        session_id: str | None = None) -> tuple[str, str, str]:
    """Only the URL is required. Token and session id are optional: an empty token means
    no Authorization header; an empty session id is discovered from GET /v1/session."""
    url = (url or "").strip().rstrip("/")
    token = (token or "").strip()
    session_id = (session_id or "").strip()
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.netloc:
        raise ControlError("market API URL must be an absolute http(s) URL, e.g. https://host")
    if url.endswith("/v1"):
        url = url[:-3]
    if len(token) > 4096 or any(c.isspace() for c in token):
        raise ControlError("bearer token must not contain spaces")
    if session_id and not _SESSION_RE.match(session_id):
        raise ControlError("session id may contain only letters, digits, . _ : -")
    return url, token, session_id


def probe(url: str, token: str, session_id: str, timeout: float = 6.0) -> dict:
    """GET /v1/session (with the bearer if one is given). Returns non-secret facts including
    the session id (discovered when not supplied); raises ControlError."""
    client = MarketClient(url, token, timeout=timeout)
    try:
        res = client.get_session()
    finally:
        client.close()
    if res.http_status is None:
        raise ControlError(f"could not reach the market API ({res.error})", 502)
    if res.http_status in (401, 403):
        raise ControlError("market API requires authorisation (HTTP %d): the server has no valid "
                           "MARKET_API_TOKEN for it" % res.http_status, 400)
    if not res.ok:
        raise ControlError(f"market API /v1/session returned {res.error}", 502)
    body = res.body or {}
    remote_sid = body.get("session_id")
    if not session_id:
        if not remote_sid or not _SESSION_RE.match(str(remote_sid)):
            raise ControlError("market API /v1/session did not report a usable session_id", 502)
        session_id = str(remote_sid)
    elif remote_sid is not None and str(remote_sid) != session_id:
        raise ControlError("session id mismatch: the API reports a different active session", 400)
    return {"session_id": session_id, "phase": body.get("phase") or body.get("state"),
            "symbol": body.get("symbol")}


def replay_settings(base: Settings, url: str, token: str, session_id: str) -> Settings:
    return dataclasses.replace(base, data_mode="replay", market_api_url=url,
                               market_api_token=token or base.market_api_token or None,
                               session_id=session_id, token_optional=True)


def offline_settings(base: Settings) -> Settings:
    return dataclasses.replace(base, data_mode="offline", market_api_url=None, session_id=None)


# ------------------------------------------------------------------ persistence
def _runtime_path(settings: Settings) -> Path:
    return Path(settings.evidence_path) / RUNTIME_FILE


def save_runtime(settings: Settings, url: str, token: str, session_id: str) -> None:
    path = _runtime_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".runtime-")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"market_api_url": url, "market_api_token": token, "session_id": session_id}, f)
        os.replace(tmp, path)
    except BaseException:
        with _suppress():
            os.unlink(tmp)
        raise


def load_runtime(settings: Settings) -> Settings | None:
    """Return replay settings from a persisted demo connection, if any and valid."""
    try:
        d = json.loads(_runtime_path(settings).read_text())
        url, token, sid = validate_connection(d.get("market_api_url"), d.get("market_api_token"),
                                              d.get("session_id"))
    except (OSError, ValueError, AttributeError):
        return None
    return replay_settings(settings, url, token, sid)


def clear_runtime(settings: Settings) -> None:
    with _suppress():
        _runtime_path(settings).unlink()


class _suppress:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return exc[0] is not None and issubclass(exc[0], OSError)


# ------------------------------------------------------------------ dataset bootstrap
def ensure_dataset(settings: Settings, url: str | None = None, md5: str | None = None) -> str:
    """Hosted containers ship without the CSV (it is DVC-tracked, not baked into the
    image). If DATASET_URL is set and the file is missing, download it from the DVC
    remote and verify the DVC md5 before use. Returns a short status string."""
    path = Path(settings.dataset_path)
    if path.exists():
        return "present"
    url = url if url is not None else os.environ.get("DATASET_URL")
    md5 = md5 if md5 is not None else os.environ.get("DATASET_MD5")
    if not url:
        return "missing"
    try:
        r = httpx.get(url, timeout=30, follow_redirects=True)
        r.raise_for_status()
        data = r.content
    except httpx.HTTPError as exc:
        log.error("dataset download failed: %s", exc)
        return "download_failed"
    got = hashlib.md5(data).hexdigest()  # noqa: S324 - DVC content address, not security
    if md5 and got != md5:
        log.error("dataset md5 mismatch: got %s expected %s; refusing to use it", got, md5)
        return "md5_mismatch"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    log.info("dataset bootstrapped from DVC remote (md5 %s)", got)
    return "downloaded"


def tail_events(settings: Settings, n: int = 25) -> list[dict]:
    path = Path(settings.evidence_path) / "agent_events.jsonl"
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 64 * 1024))
            lines = f.read().splitlines()
    except OSError:
        return []
    out = []
    for ln in lines[-n:]:
        try:
            rec = json.loads(ln)
        except ValueError:
            continue
        if isinstance(rec, dict):
            out.append({k: rec.get(k) for k in ("timestamp_utc", "session_id", "event_id", "action",
                                                "outcome", "model_version")})
    return out
