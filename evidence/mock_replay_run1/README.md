# Mock replay run 1 (docker compose, project `nvda-dev`, isolated volumes)

Command: `MOCK_SCENARIO=malformed,vol_shock MOCK_EVENTS=16 MOCK_AUTO_SECONDS=6 MOCK_POLL_SECONDS=1 make dev`
Model code: before feature clipping (see Plan log / DECISIONS "Model selection").

| Outcome | Count |
|---|---|
| Events released | 16 |
| Accepted decisions (receipts) | 13 — evt-0001..0003 missed because the mock started releasing before the app container was healthy (dev-ordering artefact; fixed: mock-api now `depends_on: app: service_healthy`) |
| PREDICTED / ABSTAINED(INVALID_DATA) | 8 / 5 (every malformed as_of bar abstained) |
| Drift detected | from evt-0010 (vol_shock onset), edge-triggered |
| Automatic retrains | 2 started → TRAIN → QUALITY_CHECK PASSED → PROMOTED; serving model_version changed in later payloads (nvda-20180221-7a811c5e, nvda-20180228-d648303e) |
| Submission failures | 0 |
| Slack alerts delivered by pipeline | NvdaDriftDetected, NvdaDataValidationFailures |

Finding that led to a fix: under the ×3 volatility shock the served probability rose to ~0.67 even after
50/50 shrinkage (raw LR ~0.79) because shocked features extrapolate linearly → added ±3σ feature clipping.

Files: predictions.jsonl, agent_events.jsonl, agent_receipts.jsonl (central evidence receipts from the mock),
models_current.json (promotion history), mock_admin_state.json (what the mock server received),
metrics_snapshot.txt, agent_status.json.
