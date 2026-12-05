"""Runtime configuration from environment variables.

Only operational settings live here. Decision thresholds are frozen in
``nvda.policy`` and are never read from the environment.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

VALID_MODES = ("offline", "replay")


class ConfigError(Exception):
    """Invalid or missing configuration."""


@dataclass(frozen=True)
class Settings:
    roll_no: str | None
    data_mode: str
    dataset_path: Path
    market_api_url: str | None
    market_api_token: str | None
    session_id: str | None
    poll_seconds: float
    bars_limit: int
    evidence_path: Path
    models_dir: Path
    mlflow_tracking_uri: str | None
    # Hosted demo: the reviewer supplies only the market API URL. Token is then optional (no
    # Authorization header when empty) and the agent follows the session the API reports
    # (adopts it, including a later new session). Env-configured replay keeps the strict rules.
    follow_session: bool = False

    @property
    def is_replay(self) -> bool:
        return self.data_mode == "replay"

    def validate_replay(self) -> None:
        """Raise ConfigError listing every credential missing for replay mode."""
        missing = [
            name
            for name, value in (
                ("ROLL_NO", self.roll_no),
                ("MARKET_API_URL", self.market_api_url),
                ("MARKET_API_TOKEN", self.market_api_token or self.follow_session),
                ("SESSION_ID", self.session_id or self.follow_session),
            )
            if not value
        ]
        if missing:
            raise ConfigError("replay mode requires: " + ", ".join(missing))

    def redacted(self) -> dict:
        d = asdict(self)
        d["market_api_token"] = "***" if self.market_api_token else None
        for k, v in d.items():
            if isinstance(v, Path):
                d[k] = str(v)
        return d

    def __repr__(self) -> str:  # never leak the token via repr/logging
        return f"Settings({self.redacted()!r})"


def _opt(env: Mapping[str, str], key: str) -> str | None:
    value = env.get(key)
    if value is None:
        return None
    value = value.strip()
    return value or None


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from ``env`` (default ``os.environ``).

    Raises ConfigError for malformed values (bad DATA_MODE, POLL_SECONDS,
    BARS_LIMIT). Missing replay credentials are checked by ``validate_replay``.
    """
    env = os.environ if env is None else env

    mode = (_opt(env, "DATA_MODE") or "offline").lower()
    if mode not in VALID_MODES:
        raise ConfigError(f"DATA_MODE must be one of {VALID_MODES}, got {mode!r}")

    raw_poll = _opt(env, "POLL_SECONDS") or "5"
    try:
        poll = float(raw_poll)
    except ValueError as exc:
        raise ConfigError(f"POLL_SECONDS must be a number, got {raw_poll!r}") from exc
    if not (poll > 0 and poll != float("inf")):
        raise ConfigError(f"POLL_SECONDS must be positive and finite, got {raw_poll!r}")

    raw_limit = _opt(env, "BARS_LIMIT") or "750"
    try:
        limit = int(raw_limit)
    except ValueError as exc:
        raise ConfigError(f"BARS_LIMIT must be an integer, got {raw_limit!r}") from exc
    if not 1 <= limit <= 1500:
        raise ConfigError(f"BARS_LIMIT must be in 1..1500, got {limit}")

    url = _opt(env, "MARKET_API_URL")
    if url:
        url = url.rstrip("/")

    return Settings(
        roll_no=_opt(env, "ROLL_NO"),  # string: leading zeros preserved
        data_mode=mode,
        dataset_path=Path(_opt(env, "DATASET_PATH") or "data/nvda.csv"),
        market_api_url=url,
        market_api_token=_opt(env, "MARKET_API_TOKEN"),
        session_id=_opt(env, "SESSION_ID"),
        poll_seconds=poll,
        bars_limit=limit,
        evidence_path=Path(_opt(env, "EVIDENCE_PATH") or "evidence"),
        models_dir=Path(_opt(env, "MODELS_DIR") or "models"),
        mlflow_tracking_uri=_opt(env, "MLFLOW_TRACKING_URI"),
    )
