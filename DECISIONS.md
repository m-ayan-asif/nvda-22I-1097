# DECISIONS — alternatives, risks, debugging, policy rationale

(Filled in per step. Each section: decision, alternatives considered, why, evidence.)

## State store: SQLite (WAL)
Single writer; atomic persist-before-send; `UNIQUE(session_id, event_id)` makes one decision per event a DB guarantee;
no extra service that can be down inside a 90 s event window; file on a named volume survives `docker compose down`.
Rejected: Postgres (extra container/credentials, only needed for multi-writer), Redis (not durable by default), plain JSON files (hand-rolled atomicity).

## Fallback instead of abstention
Abstention scores Brier 1.0; the base-rate estimate is an honest "no edge" forecast (~0.25 Brier). The fallback is visible:
`model_version="baseline-fallback"`, own artifact hash, metric `nvda_fallback_active`, Slack alert. Corrupt inputs still abstain (INVALID_DATA).
