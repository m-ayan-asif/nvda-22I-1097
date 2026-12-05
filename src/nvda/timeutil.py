"""UTC time helpers (RFC 3339 with a trailing ``Z``)."""
from __future__ import annotations

from datetime import UTC, datetime


def utc_now_iso() -> str:
    """Current time as RFC 3339 UTC, millisecond precision, ``Z`` suffix."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_utc(s: str) -> datetime:
    """Parse an RFC 3339 / ISO 8601 timestamp into an aware UTC datetime.

    Accepts a ``Z`` suffix or an explicit offset; a naive value is assumed UTC.
    Raises ``ValueError`` on malformed input.
    """
    if not isinstance(s, str) or not s.strip():
        raise ValueError(f"not a timestamp: {s!r}")
    text = s.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)
