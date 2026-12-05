# DECISIONS — alternatives, risks, debugging, policy rationale

(Filled in per step. Each section: decision, alternatives considered, why, evidence.)

## State store: SQLite (WAL)
Single writer; atomic persist-before-send; `UNIQUE(session_id, event_id)` makes one decision per event a DB guarantee;
no extra service that can be down inside a 90 s event window; file on a named volume survives `docker compose down`.
Rejected: Postgres (extra container/credentials, only needed for multi-writer), Redis (not durable by default), plain JSON files (hand-rolled atomicity).

## Fallback instead of abstention
Abstention scores Brier 1.0; the base-rate estimate is an honest "no edge" forecast (~0.25 Brier). The fallback is visible:
`model_version="baseline-fallback"`, own artifact hash, metric `nvda_fallback_active`, Slack alert. Corrupt inputs still abstain (INVALID_DATA).

## Data validation (`nvda.validation`, `nvda.history`, `nvda.data`)
- **Volume**: JSON has one number type, so integral floats (`1e8`, `100.0`) are accepted and coerced to int; `1.5`,
  negatives, bools, strings, null, NaN/inf and values above a sanity cap of 1e13 (keeps int64 safe) are `bad_volume`.
- **Duplicates**: identical copies of a date -> keep one (`duplicate_identical`, non-fatal); conflicting copies -> all
  copies dropped (`duplicate_conflict`) because we cannot know which is right; if that date is `as_of`, `latest_valid`
  is False. Int and float volumes with equal values (e.g. `100` vs `100.0`) count as identical for validation, while
  the canonical hash keeps raw types — intentional: `data_sha256` is over the bytes as received.
- **Row-level isolation**: a bad row drops only itself; out-of-order input is flagged `not_ascending` and sorted; bars
  dated after `as_of` are dropped (`future_date`); `latest_valid` = the `as_of` bar was received and passed.
- **Snapshot is authoritative**: in `merge_history` a covered date that is now invalid is removed (becomes a gap) rather
  than keeping the stale base row; repaired bars replace old ones. Labels therefore use the next *valid* close.
- **Canonical hash robustness**: bars without a string date sort after dated bars in received order, so hashing never
  crashes on malformed rows; `None` only when JSON serialization fails (NaN/inf/unencodable).
