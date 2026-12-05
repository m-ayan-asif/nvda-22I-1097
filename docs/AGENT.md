# Agent (`nvda.agent`)

Started automatically by the API lifespan (`nvda.api.create_app` -> `nvda.agent.build_agent(settings)`); also
`python -m nvda.agent run` (loop only) and `python -m nvda.agent train` (used by `make train`).

## States (`/agent/status.state`)
| State | Meaning |
|---|---|
| STARTING | loading history, bootstrapping/loading the model |
| CONFIG_ERROR | replay without ROLL_NO/MARKET_API_URL/MARKET_API_TOKEN/SESSION_ID: logged, no polling; /health 200, /ready 503 |
| OFFLINE_READY | offline mode: one local prediction for the last CSV bar made, idle, no central calls |
| WAITING | replay, session WAITING (warm-up bars merged once) or between events |
| PROCESSING | handling a new OPEN event (fetch -> validate -> drift -> decide -> submit) |
| SUBMITTED | decision for the current OPEN event persisted (and receipt attached when accepted) |
| CLOSED | session CLOSED; only an identical retry of a stored, unreceipted payload |
| FINISHED | final bars merged, labels settled, prediction polling stopped; evidence outbox drains until the evidence cutoff |
| ERROR | startup failed (process stays alive) |

## Actions (`last_action`, `agent_events.jsonl`, central `/v1/agent-events`)
FETCH (outcomes OK, MISMATCH_DISCARDED, OK_LOCAL_CSV), VALIDATE (PASSED/FAILED), DRIFT_CHECK
(DETECTED/NOT_DETECTED/INSUFFICIENT_DATA), PREDICT, ABSTAIN (reason code), SUBMIT (ACCEPTED), RETRAIN_REQUESTED
(STARTED/BLOCKED/QUEUED), TRAIN (SUCCEEDED/BLOCKED), QUALITY_CHECK (PASSED/FAILED/RECORDED_BOOTSTRAP),
PROMOTE (PROMOTED), REJECT (REJECTED), ERROR (SESSION_MISMATCH, FETCH_FAILED, SUBMIT_CONFLICT/REJECTED/FAILED,
TRAIN_FAILED, PROMOTION_FAILED, AUTH_FAILED, LOOP_EXCEPTION, ...).

## Per OPEN event
1. Skip if a decision exists for (session_id, event_id) (SQLite UNIQUE); if it has no receipt and is PENDING/FAILED,
   resend the *stored* payload before the deadline.
2. FETCH `/v1/bars?limit=BARS_LIMIT`; session_id/event_id/as_of must equal the session response, otherwise discard,
   re-poll the session and retry until the deadline. Raw response archived once to
   `EVIDENCE_PATH/snapshots/<session>/<event>.json` (never overwritten); `data_sha256 = canonical_sha256(bars)`.
3. VALIDATE; merge valid rows into history (snapshot authoritative for its dates); settle matured labels
   (as_of and target_date closes both valid) -> `settled` table, rolling Brier/accuracy/balanced accuracy/coverage.
4. DRIFT_CHECK (`nvda.drift.check_drift`) -> statistic/threshold/window in evidence.
5. Decide: INVALID_DATA if the as_of bar is invalid or the snapshot cannot be serialized; INSUFFICIENT_DATA if
   features cannot be computed; else predict with champion -> previous -> baseline-fallback (model trained_through
   must be <= as_of); blend with the rolling-60 baseline: weight 0.5 always (`BASE_BLEND_WEIGHT`), 0.75 while a
   drift alert is active (`DRIFT_SHRINK_WEIGHT`), 0 for `baseline-fallback` (no double blend); PREDICT details carry
   p_model, p_baseline, blend_weight, drift_shrink_applied, p_final (= payload probability_up). MODEL_UNAVAILABLE if
   nothing works.
6. `store.save_pending` (persist before send) -> POST with retry until the deadline (one predictions.jsonl record per
   attempt) -> attach receipt. 409/401/403/422 are not retried.
7. If drift was actionable (or a retrain is pending) -> background retrain -> gate -> promote/reject.

## Files
`EVIDENCE_PATH/predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`, `state.db` (decisions, history,
settled, outbox, kv: `drift:<session>`, `retrain_pending`), `snapshots/<session>/{warmup,<event_id>,final}.json`;
`MODELS_DIR/<version>/` + `current.json`.

Offline: session_id `offline`, event_id `offline-<as_of>`, target_date null (never computed), predictions.jsonl record
with `attempt_no` 0, `http_status` null, `receipt` null, `error` "offline: not submitted".

## Robustness rules
- Warm-up bars are merged only from a WAITING snapshot (`event_id` null); an OPEN snapshot seen during warm-up is
  left to the OPEN path.
- Bars are re-fetched until `deadline - (2 s submit margin + 1 s decide time)`. If none could be obtained (and the
  event did not move on) the agent submits a justified `ABSTAINED/INVALID_DATA` envelope with `data_sha256` null
  (ABSTAIN reason "bars unavailable before deadline") instead of missing the event.
- Any exception in validate/drift/decide is caught: ERROR `DECISION_FAILED` trace + one persisted and submitted
  `ABSTAINED/MODEL_UNAVAILABLE` envelope, so every event gets exactly one decision and is never re-fetched.
- `attempt_no` in predictions.jsonl is persisted per (session, event) in SQLite kv (`attempts:<session>:<event>`) and
  keeps increasing across polls and restarts.
- Session-poll failures back off to `max(poll, min(2*poll, 10 s))` (or Retry-After if longer) with one ERROR trace per
  failure streak.
- FINISHED: final bars are retried with backoff until `evidence_deadline_utc`; a pending (blocked) retrain is
  resumed and awaited before the evidence outbox is drained.
- Bootstrap training (no champion in MODELS_DIR) runs before polling starts. It takes ~2 s on the dev CSV (well within
  the WAITING phase and far below a 90 s event window), so it is kept synchronous for simplicity.
