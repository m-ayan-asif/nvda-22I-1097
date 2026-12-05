# PLAN — NVDA Market Intelligence (roll 22I-1097)

Initial plan, committed at ~minute 65 of 240. Evolution is tracked in the
"Plan log" section at the bottom and in Git history.

## 1. Goal
A self-operating service that, for every replay OPEN event, fetches the visible NVDA
daily bars, validates them, checks drift, predicts P(next close > close) and submits
it to the central API before the deadline — with drift-triggered retraining behind a
quality gate, full evidence trails, monitoring and Slack alerting.

## 2. Architecture
```
docker compose
├── app           FastAPI :8000 + asyncio agent loop (same process); training in a child process
├── mlflow        tracking server (SQLite backend + artifact volume)
├── prometheus    scrapes app:8000/metrics, evaluates alert rules
├── alertmanager  -> Slack (#nvda-22i-1097-alerts), webhook injected at runtime via file
├── grafana       provisioned datasource + dashboard
└── mock-api      (profile "dev") student-built mock of the instructor v1 contract
volumes: evidence (jsonl, SQLite state, raw snapshots), models, mlflow, prometheus, grafana
```
Key decisions (full rationale in DECISIONS.md):
- **State:** SQLite (WAL) — single writer, atomic persist-before-send, `UNIQUE(session_id,event_id)` enforces one decision per event; no extra service to fail.
- **Model:** humble, calibrated classifier (regularized logistic regression expected) on scale-free features; chosen by walk-forward Brier vs. the 60-label baseline and a GBM.
- **Fallback chain:** champion → previous → `baseline-fallback` (submitted as PREDICTED, visibly versioned, alerted). Abstain only for invalid data (INVALID_DATA) or when even the baseline is impossible.
- **Drift:** volatility ratio, log-volume shift, KS on returns (data) + rolling Brier vs baseline on matured labels (performance). Edge-triggered with cooldown → automatic retrain.
- **Gate:** candidate must be finite/in-range and not worse than incumbent (+0.005 Brier) nor baseline (+0.01) on a recent holdout; pass → atomic promote + reload + sha check; fail → keep incumbent.
- **Offline mode:** loads/trains model, makes one local prediction on the last CSV bar, never contacts central API. Full loop demonstrated with replay mode against our own mock.
- **Initial model:** trained on first start if the models volume is empty; logged to MLflow; `make train` available.
- **Registry:** GHCR `ghcr.io/m-ayan-asif/nvda-22i-1097`, pushed with the ephemeral `GITHUB_TOKEN` (no stored registry secrets).

## 3. README requirements graph
```mermaid
graph TD
  R[NVDA service] --> D[Data] & M[ML] & L[Lifecycle] & A[Agent/replay] & API[API :8000] & O[Monitoring/adaptation] & DV[DevOps] & T[Tests] & S[Submission]
  D --> D1[NVDA OHLCV ingest + validation] & D2[DVC v1 + v2, packaged remote] & D3[snapshot authoritative, raw archive]
  M --> M1[label next close > close, ties DOWN] & M2[walk-forward eval: Brier/acc/bal-acc/coverage] & M3[probability_up vs 60-label baseline]
  L --> L1[MLflow runs + lineage] & L2[versioned model, sha256, trained_through <= as_of] & L3[promotion gate + rollback]
  A --> A1[poll session phases] & A2[FETCH-VALIDATE-DRIFT-PREDICT-SUBMIT] & A3[idempotent, persist before send, restarts] & A4[retry classes] & A5[agent-events outbox] & A6[3 jsonl logs]
  API --> API1[health ready prediction/latest metrics agent/status]
  O --> O1[required metrics] & O2[Grafana panels] & O3[Alertmanager to Slack] & O4[drift -> auto retrain, blocked -> resume] & O5[gate pass/fail]
  DV --> DV1[compose + named volumes] & DV2[offline/replay switch, creds check] & DV3[GHA test+build+publish] & DV4[make test / make train]
  T --> T1[quality, leakage, contract, duplicates, promotion/fallback]
  S --> S1[README PLAN DECISIONS challenge prompts] & S2[submission.json, manifest, evidence/]
```

## 4. Steps (agent per step; orchestrator commits after README verification)
| Step | Scope | Budget | Depends on |
|---|---|---|---|
| 0 | Repo, PLAN, contracts, policy, first commit | 10m | — |
| 1 | Data ingest, validation, history merge, DVC v1/v2 + packaged remote, tests | 15m | 0 |
| 2 | Features, labels, model selection (walk-forward), train + MLflow, manifest, leakage tests | 20m | 1 |
| 3 | Registry, gate, metrics, FastAPI endpoints, tests | 15m | 2 |
| 4 | Store, client, evidence outbox, drift, agent loop, retrain/promote, tests | 35m | 3 |
| 5 | Mock instructor API + end-to-end scenario tests | 15m | contracts (parallel with 1–3) |
| 6 | Dockerfile, compose, Prometheus rules, Alertmanager→Slack, Grafana dashboard | 25m | contracts (parallel); boot test after 4 |
| 7 | GitHub Actions: test, build, GHCR publish | 10m | 6 |
| 8 | README, DECISIONS, evidence export, submission.json, prompts.jsonl | 20m | all |
| 9 | Buffer + individualized challenge (challenge.md) | 15m | — |

Verification: after every step a README-verifier agent audits the step against the README + gap list below; findings are fixed before commit.

## 5. Gaps found when verifying this plan against the README (all in scope)
1. `make train` uses currently visible (merged) data in replay.
2. Replay with missing credentials → clear CONFIG_ERROR, /ready 503, /health 200.
3. Poll interval obeys server `poll_seconds`.
4. `data_sha256` over **received** bars (canonical JSON); null only for INVALID_DATA abstention.
5. `trained_through` includes label dates (next-day close) and is ≤ as_of.
6. `nvda_predictions_total` counts accepted (receipted) records only.
7. Evidence body < 64 KiB; evidence_id ≤ 128 chars.
8. WAITING warm-up bars merged; train/gate if they extend beyond training cutoff.
9. `.env.example` documents frozen criteria as comments; no env override.
10. Loader accepts raw multi-ticker CSV (`Name` filter) and NVDA-only CSV.
11. Live coverage, accuracy, balanced accuracy, Brier tracked after labels mature.
12. `predictions.jsonl` one record per attempt incl. transport errors (`attempt_no`, `http_status` null).

Out of scope: Kubernetes bonus (only if ahead at ~minute 200), customer UI.

## 6. Risks
- Time (180 min left at plan commit) → parallel agents, fixed contracts, strict budgets.
- Integration drift between agents → `docs/CONTRACTS.md` is binding.
- Replay price basis may differ from 2013–2018 CSV → scale-free features, drift flags level jumps.
- Few replay events → small-sample drift rules with minimum sample requirements.
- Slack webhook → user-managed, never in Git.

## Plan log
- v1 (min ~65): initial plan.
- v1.1 (min ~75): registry switched back from Docker Hub to GHCR (earlier confusion with GitHub Classroom); no secrets needed.
- v1.2 (min ~170): mock replay showed LR extrapolating under a ×3 vol shock (p≈0.79 raw) → added ±3σ feature clipping (walk-forward Brier unchanged within 1e-5); dev replay isolated in its own compose project so synthetic data can never reach the real model volume; Azure Blob DVC remote added at instructor request (data must be remotely hosted).
