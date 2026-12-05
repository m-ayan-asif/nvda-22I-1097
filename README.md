# NVDA Market Intelligence — roll 22I-1097

A self-operating research service that, for every replay event, fetches the visible NVDA daily bars from the
central API, validates them, checks for drift, predicts **P(next close > today's close)**, and submits the
forecast before the deadline. It retrains automatically when drift is detected, behind a quality gate with
rollback. Every decision leaves evidence on disk (JSONL logs, SQLite state, raw snapshots), in MLflow and in
Prometheus/Grafana, and alerts go to Slack.

> This is a **simulated research service** built for a course lab. It is **not investment advice** and must not
> be used to trade. See [Commercial limitations](#commercial-limitations).

Related documents: [PLAN.md](PLAN.md) (initial plan and how it changed), [DECISIONS.md](DECISIONS.md)
(alternatives, risks, policy rationale), [docs/CONTRACTS.md](docs/CONTRACTS.md),
[docs/AGENT.md](docs/AGENT.md), [docs/CI.md](docs/CI.md), [docs/DATA_VERSIONS.md](docs/DATA_VERSIONS.md),
[challenge.md](challenge.md), [submission.json](submission.json).

**Submitted code commit:** `c40d0f96575ec8e95649868bc0ff1ac30518d46f` (the commit after it only adds this line to the README).

## Links

| What | URL |
|---|---|
| **Live demo (pop-up to connect the market API)** | https://nvda-22i-1097.lemonmeadow-91cd67c4.centralindia.azurecontainerapps.io |
| Live status / prediction / metrics / API docs | https://nvda-22i-1097.lemonmeadow-91cd67c4.centralindia.azurecontainerapps.io/agent/status · https://nvda-22i-1097.lemonmeadow-91cd67c4.centralindia.azurecontainerapps.io/prediction/latest · https://nvda-22i-1097.lemonmeadow-91cd67c4.centralindia.azurecontainerapps.io/metrics · https://nvda-22i-1097.lemonmeadow-91cd67c4.centralindia.azurecontainerapps.io/docs |
| Container image (GHCR, built by CI) | `ghcr.io/m-ayan-asif/nvda-22i-1097:latest` — https://github.com/users/m-ayan-asif/packages/container/package/nvda-22i-1097 |
| CI runs | https://github.com/m-ayan-asif/nvda-22I-1097/actions |
| Remote data (DVC remote on Azure Blob, anonymous read) | https://nvda22i1097dvc.blob.core.windows.net/nvda-dvc/store (`dvc pull -r azure-public`) |
| Dataset v2 object (md5 `42b763422347afac23e5491c4f9b03a7`) | https://nvda22i1097dvc.blob.core.windows.net/nvda-dvc/store/files/md5/42/b763422347afac23e5491c4f9b03a7 |
| Slack alerts | workspace https://mlopsayanasif.slack.com, channel `#nvda-22i-1097-alerts` |
| Local stack (after `make up`) | API http://localhost:8000 · Grafana http://localhost:3000 · Prometheus http://localhost:9090 · MLflow http://localhost:5000 |

## Hosted demo (live)

**Live URL:** https://nvda-22i-1097.lemonmeadow-91cd67c4.centralindia.azurecontainerapps.io (Azure Container Apps, HTTPS, single replica, image built by CI and pushed to GHCR).

1. Open the URL. A pop-up asks only for the **market API base URL**: no token, no session id.
2. **Validate and start.** The service calls `GET /v1/session` on that URL and follows the `session_id` it reports
   (if none is reported yet it waits; if the instructor starts a new session it adopts it, logged as
   `FETCH / SESSION_ADOPTED`; decisions stay keyed by (session, event) so nothing is double-submitted). No bearer
   token or session id is needed. An unreachable host or an error response is rejected with a clear message and
   the agent is left untouched. It then switches the running agent from offline to replay
   mode. From that point it runs on its own: one prediction per event, abstention on invalid data, drift and
   data-quality checks, gated retraining, receipts, and evidence posted to `/v1/agent-events`.
3. The page refreshes every 3 s with agent state, the latest prediction and recent agent events, and links to
   `/agent/status`, `/prediction/latest`, `/metrics` and `/docs`.

Design and safety: the pop-up only supplies the connection URL (the local `docker compose` path still reads
`.env`); no decision logic changes. The connection is kept in `runtime_config.json`
(mode 0600, container-local) so a container restart resumes the same session; SQLite keeps one decision per
(session, event). A running session cannot be replaced by another visitor (HTTP 409 until **Stop replay**). Setting
`CONTROL_KEY` makes start/stop require the `X-Control-Key` header. The image ships without the CSV: at start it is
fetched from the DVC Azure remote and checked against the DVC md5. Deploy or update with
`scripts/deploy_azure.sh`. Limits: the endpoint is public (anyone with the URL can view status, and can start a
session when none is running, unless `CONTROL_KEY` is set); it makes server-side requests only to the URL that is
entered, over http(s), with a 6 s timeout, and never returns the response body. Storage is ephemeral, so a new
revision starts with empty state. The Prometheus/Grafana/Alertmanager stack runs in `docker compose` locally,
not in the hosted demo.

## Architecture

```
                         instructor central API (MARKET_API_URL, replay only)
                          /v1/session  /v1/bars  /v1/predictions  /v1/agent-events
                                         ^
                                         | HTTPS, bearer token (never logged)
 docker compose (project "nvda")         |
 +---------------------------------------+-------------------------------------------+
 |  app :8000  FastAPI + asyncio agent loop (one process; training in a child proc)  |
 |    poll -> FETCH -> VALIDATE -> DRIFT_CHECK -> PREDICT/ABSTAIN -> SUBMIT          |
 |    drift -> RETRAIN -> QUALITY_CHECK -> PROMOTE / REJECT (reload + sha check)     |
 |    volumes: evidence:/evidence   models:/models   ./data/nvda.csv:/data (ro)      |
 |        |  runs, params, metrics, model registry       ^ scrape /metrics           |
 |        v                                               |                          |
 |  mlflow :5000 (volume mlflow)          prometheus :9090 (alerts.yml) ---------+   |
 |                                            |                                  |   |
 |                                  grafana :3000 (dashboard)   alertmanager :9093 --> Slack
 |  mock-api :9000 (profile "dev" only: our mock of the instructor v1 contract)      |
 +-----------------------------------------------------------------------------------+
```

| Component | Where | Role |
|---|---|---|
| `app` | `Dockerfile`, `src/nvda/` | FastAPI API (`api.py`) plus the agent (`agent.py`), started by the API lifespan. Also contains: client (`client.py`), validation (`validation.py`, `history.py`), features/model (`features.py`, `model.py`, `train.py`), drift (`drift.py`), gate and registry (`gate.py`, `registry.py`), SQLite store (`store.py`), metrics (`metrics.py`), frozen criteria (`policy.py`). |
| `mlflow` | `docker/mlflow/` | Tracking server (SQLite backend plus artifact volume), registered model `nvda-direction`. |
| `prometheus` | `monitoring/prometheus/` | Scrapes `app:8000/metrics` and evaluates the alert rules. |
| `alertmanager` | `monitoring/alertmanager/alertmanager.yml` | Routes every alert to Slack `#nvda-22i-1097-alerts`. The webhook comes from `.env`. |
| `grafana` | `monitoring/grafana/` | Provisioned Prometheus datasource and the `nvda.json` dashboard (home dashboard). |
| `mock-api` | `mock/mock_server.py` | Development only (`--profile dev`): replays the dev CSV through the v1 contract, with scenarios (`MOCK_SCENARIO`). |

## Quick start

Requirements: Docker with Compose v2. For running on the host: [uv](https://docs.astral.sh/uv/) and Python from `.python-version`.

```bash
cp .env.example .env          # edit ROLL_NO / DATA_MODE / SLACK_WEBHOOK_URL; replay credentials come from the instructor
uv run dvc pull -r azure-public   # materialise data/nvda.csv from the Azure-hosted DVC remote (the app mounts it read-only; `make up` does this automatically if the file is missing)
# If you ran compose BEFORE pulling, Docker may have created an empty directory data/nvda.csv: `rm -rf data/nvda.csv` and pull again.
docker compose up --build -d  # same command in both modes (or: make up)
docker compose ps             # all services become healthy (the app takes about 1-2 minutes on first boot)
```

- **Offline mode (default, `DATA_MODE=offline`)** needs no central credentials. On an empty `models` volume the app
  trains and promotes a bootstrap model from `DATASET_PATH`, makes one local prediction for the last CSV bar
  (session `offline`, not submitted), and then stays idle in state `OFFLINE_READY`.
- **Replay mode (`DATA_MODE=replay`)**: set `MARKET_API_URL` (base URL **without** `/v1`), `MARKET_API_TOKEN` and
  `SESSION_ID` in `.env`, then run the same `docker compose up --build -d`. The listener starts automatically. If a
  credential is missing, the app logs a clear `CONFIG_ERROR`, `/health` stays 200 and `/ready` returns 503.
- **Local replay against the bundled mock:** `make dev`. This starts the stack plus `mock-api` with
  `DATA_MODE=replay MARKET_API_URL=http://mock-api:9000` and a dev token/session. `.env` is not edited.
- `docker compose down` (or `make down`) keeps every named volume (`evidence`, `models`, `mlflow`, `prometheus`, `grafana`).
  Restarting reloads the champion model and resumes from `state.db`.

### Make targets

| Command | What it runs |
|---|---|
| `make test` | `uv run python -m pytest -q` on the host, or `python -m pytest -q` inside the container (uv is not installed there). |
| `make docker-test` | `docker compose exec app make test`, which runs the suite inside the deployed image. |
| `make train` | `python -m nvda.agent train`: trains a candidate on the visible data (the dev CSV plus history stored in `state.db`), runs the quality gate, and promotes the candidate only if it passes. The result is logged to MLflow. |
| `make docker-train` | `docker compose exec app make train`, which trains against the deployment's volumes and MLflow. |
| `make up` / `make dev` / `make down` | Start (configured mode) / start the replay-against-mock stack / stop (volumes kept). |
| `make logs`, `make ps`, `make config` | Follow app logs, show service status, validate `compose.yaml`. |
| `make data` | `dvc pull` from the Azure-hosted remote (`azure-public`), falling back to the in-repo `localstore`. |
| `make export-evidence` | Copy runtime evidence out of the running app container (see [Evidence](#evidence)). |

## Endpoints

| URL | Purpose |
|---|---|
| `http://localhost:8000/health` | `{"status":"ok","roll_no":...}` while the process is alive. |
| `http://localhost:8000/ready` | 200 `{"ready":true,"model_version":...}` once a model is loaded, otherwise 503. |
| `http://localhost:8000/prediction/latest` | Envelope of the last attempted prediction (404 before the first). Contains no secrets. |
| `http://localhost:8000/metrics` | Prometheus exposition: `nvda_predictions_total{status}`, `nvda_data_validation_failures_total`, `nvda_drift_detected`, `nvda_model_retrains_total{outcome}`, `nvda_prediction_latency_seconds`, `nvda_submission_failures_total`, plus `nvda_fallback_active`, `nvda_model_info`, `nvda_drift_statistic`, `nvda_rolling_brier`, `nvda_evidence_outbox_pending`, `nvda_agent_last_poll_timestamp_seconds`, `nvda_ready`. |
| `http://localhost:8000/agent/status` | `{roll_no,last_event_id,state,last_action,model_version,drift_detected,last_receipt_id,...}`. States and actions are listed in [docs/AGENT.md](docs/AGENT.md). |
| `http://localhost:3000` | Grafana. Anonymous viewers are allowed; the admin login comes from `GRAFANA_ADMIN_USER`/`GRAFANA_ADMIN_PASSWORD`. |
| `http://localhost:9090` | Prometheus (rules on the Alerts page). |
| `http://localhost:9093` | Alertmanager. |
| `http://localhost:5000` | MLflow UI (experiment `nvda-training`, registered model `nvda-direction`). |
| `http://localhost:9000` | mock-api (only with `make dev`). |

You can change host ports with `APP_PORT`, `GRAFANA_PORT`, `PROMETHEUS_PORT`, `ALERTMANAGER_PORT`, `MLFLOW_PORT` and
`MOCK_PORT`. Port 8000 is the local service; it is not the instructor URL.

## Data and DVC

- Source: the instructor dev CSV, filtered to `NVDA` by `scripts/ingest.py` and validated by `nvda.validation`.
  Output columns: `date,open,high,low,close,volume`.
- Two DVC versions are tracked: **v1** (2013-02-08..2016-12-30, 982 rows, used for the initial model) and **v2**
  (2013-02-08..2018-02-07, 1259 rows, current). Pointers are in `data/nvda.csv.dvc` and
  `data/versions/nvda_v{1,2}.dvcref`. Hashes and reproduction steps are in [docs/DATA_VERSIONS.md](docs/DATA_VERSIONS.md).
- During replay, raw API responses are archived once per event under `EVIDENCE_PATH/snapshots/<session>/` and are
  authoritative for their dates. Each record carries `data_sha256` (the canonical hash of the bars).

### Remotes

| Remote | Location | Use |
|---|---|---|
| `localstore` (default) | `dvc-store/`, committed to Git as a packaged cache | `uv run dvc pull` works offline right after `git clone`. CI uses it as well. |
| `azure-public` | Azure Blob container `nvda-dvc` (storage account `nvda22i1097dvc`, anonymous read-only over HTTPS) holding both data versions | `uv run dvc pull -r azure-public` — no credentials needed. This is the remotely hosted copy; CI pulls from it and falls back to `localstore`. |
| `azure` | Same container through the Azure API, used only for `dvc push` (key kept in git-ignored `.dvc/config.local`) | `uv run dvc push -r azure` |

## MLflow lineage and model registry

- Every training run (bootstrap, `make train`, drift retrain) logs params, walk-forward/holdout metrics, data
  version/sha256 and the model artifact. The run id is copied into the model's `meta.json` and into the TRAIN agent event.
- Promotion tags the run and sets the registered-model alias **`champion`** on `nvda-direction`. The local registry
  (`MODELS_DIR/current.json` plus `<version>/model.joblib`, `meta.json`) keeps `champion` and `previous` for rollback.
- Exported records in the repository:
  `evidence/mlflow_runs.json` (runs exported by `scripts/export_mlflow_runs.py`, from the local file store used during
  development), `evidence/promotion_record.json` (promotion history including the MLflow alias result),
  `evidence/model_manifest.json` (current champion), `evidence/model_manifest_v1.json` (initial v1 model), and
  `evidence/models/` (copies of the model artifacts).

## Model summary

The task is to predict the label `close[t+1] > close[t]`, where ties count as DOWN. The output is `probability_up`.

- Features: 15 scale-free OHLCV features (returns over 1/2/5/10/20 days, realised volatility, volume z-score, range,
  candle body, distance to moving averages, gap). All are computed strictly from bars up to `as_of`.
- Selection: walk-forward evaluation with a rolling 750-day train window and 17 blocks of 60 days (988 out-of-sample
  predictions). Candidates were 5 logistic regressions and a shallow gradient-boosted tree, compared against the
  instructor baseline (UP fraction of the last 60 labels, clipped to [0.05, 0.95]). Results are in
  `evidence/model_selection.json`.

| Model (walk-forward, n=988) | Brier | Accuracy | Balanced acc. | Brier skill vs baseline |
|---|---|---|---|---|
| baseline (60-label UP rate) | 0.2512 | 0.507 | 0.483 | 0 |
| **logreg C=0.001 (selected)** | **0.2478** | 0.545 | **0.500** | **+1.3 %** |
| logreg C=0.01 | 0.2492 | 0.533 | 0.503 | +0.8 % |
| HGB depth 2 | 0.2553 | 0.514 | 0.494 | -1.6 % |

- Champion `nvda-20180207-1ac72ff1` (`evidence/model_manifest.json`) was trained on 750 rows through 2018-02-07 on
  data v2. On the last-60-day holdout it scored Brier 0.2438 against a baseline of 0.2498 (+2.4 % skill), with
  accuracy 0.567, **balanced accuracy 0.50** and coverage 1.0.
- **Honest reading:** the model has no real directional skill (balanced accuracy ≈ 0.50). The small Brier
  improvement comes from calibration: strong regularisation keeps the probabilities close to the base rate. That is
  the intended behaviour for a near-random target.
- **Served probability:** always a 50/50 blend of the model and the instructor-rule rolling-60 baseline
  (`BASE_BLEND_WEIGHT`), because the model is essentially a low-variance base-rate estimate (AUC 0.511) that loses to
  the rolling baseline under a base-rate shift (DECISIONS.md "Limits of the evidence").

## Drift detection and adaptation

The criteria are frozen as constants in `src/nvda/policy.py`; environment variables cannot override them. The
rationale and calibration are in [DECISIONS.md](DECISIONS.md) ("Drift detection", "Reaction to drift").

- **Data drift** compares the last 20 bars with a reference of up to 250 bars before the model's cutoff, using three
  statistics: volatility ratio (>2.0 or <0.35), log-volume shift (>2.0 reference std), and a KS test on returns (p<0.01).
  **Performance drift**: the rolling Brier over the last 20 matured predictions is more than 0.05 worse than the
  baseline.
- Alerts are edge-triggered with a 5-event cooldown. While an alert is active, the baseline weight of the always-on
  blend rises from 0.5 to 0.75 (`DRIFT_SHRINK_WEIGHT`), and a retrain runs in the background. The quality gate (finite, in range, not worse than the
  incumbent or baseline on the recent holdout) then decides between promote+reload+sha-verify and reject (the
  incumbent stays). Serving falls back champion -> previous -> `baseline-fallback`.
- **Data quality is checked when drift is evaluated and before retraining.** Drift statistics use validated bars
  only, and every `DRIFT_CHECK` event records a `data_quality` block. If more than 25 % of the last 20 snapshots
  were malformed, the retrain is logged `RETRAIN_REQUESTED / BLOCKED_DATA_QUALITY`, stays pending, and resumes
  automatically once quality recovers. Large moves and gaps are warnings only, because a genuine price shift is the
  drift we must retrain on. Metric: `nvda_data_quality_invalid_ratio`; alert: `NvdaDataQualityDegraded`.

## Agent

[docs/AGENT.md](docs/AGENT.md) describes the state machine (`STARTING`, `OFFLINE_READY`, `WAITING`, `PROCESSING`, `SUBMITTED`,
`CLOSED`, `FINISHED`, `CONFIG_ERROR`, `ERROR`), the actions, the per-event pipeline, idempotence
(`UNIQUE(session_id,event_id)`, persist before send, resend of the stored payload) and the retry classes.
Integration payloads are documented in [docs/CONTRACTS.md](docs/CONTRACTS.md).

## Evidence

| What | Where |
|---|---|
| Model selection, manifests, promotion record, MLflow run export | `evidence/*.json`, `evidence/models/` (in Git) |
| Prediction attempts, agent decision traces, receipts | `predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl` in the **`evidence` named volume** (`EVIDENCE_PATH=/evidence`) |
| Durable state (decisions, history, settled labels, outbox) | `state.db` (SQLite WAL) in the `evidence` volume |
| Raw API snapshots | `snapshots/<session>/{warmup,<event_id>,final}.json` in the `evidence` volume |
| Served models | `models` named volume (`current.json`, `<version>/model.joblib`, `meta.json`) |
| MLflow runs/registry | `mlflow` named volume; UI at :5000 |

You can inspect the volumes in place with `docker compose exec app ls /evidence /models`. To export a copy into the
repository while the stack is running:

```bash
make export-evidence    # -> evidence/runtime_export/<UTC timestamp>/{evidence,models}/ + SHA256SUMS
```

`scripts/export_evidence.sh` takes a consistent SQLite backup of `state.db` and copies the JSONL logs, snapshots,
`current.json`, every `meta.json` and model artifacts up to 5 MB. It never copies `.env` or secret-like files,
redacts any Slack webhook URL it finds, and writes `SHA256SUMS`.

## Monitoring and alerts

Prometheus rules (`monitoring/prometheus/alerts.yml`):

| Alert | Fires when |
|---|---|
| `NvdaDataValidationFailures` | `nvda_data_validation_failures_total` increased in the last 10 min |
| `NvdaDriftDetected` | `nvda_drift_detected == 1` |
| `NvdaSubmissionFailures` | `nvda_submission_failures_total` increased in the last 10 min |
| `NvdaFallbackActive` | the serving model is not the champion for 30 s |
| `NvdaAgentStalled` | no session poll for >120 s (after the first poll) |
| `NvdaAppDown` | the scrape target `nvda-app` is down for 30 s (inhibits Stalled/Fallback) |

Alertmanager sends all alerts, including resolutions, to Slack `#nvda-22i-1097-alerts`. Alertmanager cannot expand
environment variables, so at container start the compose entrypoint writes `SLACK_WEBHOOK_URL` from `.env` to
`/tmp/slack_url` (mode 600) and the config references it via `slack_api_url_file`. The URL never appears in Git, in
the config file or in logs. Grafana shows predictions, latency, validation failures, drift statistics, rolling
Brier, retrains and fallback state.

## CI/CD

The workflow is `.github/workflows/ci.yml`; details are in [docs/CI.md](docs/CI.md). It has three jobs: `test`
(`uv sync --frozen`, `dvc pull` from the packaged remote, pytest with a JUnit artifact), `secret-scan`, and `build`
(Buildx with OCI labels). The build pushes to **`ghcr.io/m-ayan-asif/nvda-22i-1097`** only on `main` and `v*` tags,
with tags `sha-<short>`, `main`, `latest`, `<VERSION>-<short>` and semver. It authenticates with the ephemeral
`GITHUB_TOKEN`. The version comes from `VERSION`.

## Configuration

All keys are listed in `.env.example`. `.env` is git-ignored. Paths refer to locations inside the container.

| Variable | Default | Meaning |
|---|---|---|
| `ROLL_NO` | — | Roll number, kept as a string (`22I-1097`). |
| `DATA_MODE` | `offline` | `offline` or `replay`. This is the only switch between modes. |
| `DATASET_PATH` | `/data/nvda.csv` | Mounted dev CSV (host file `HOST_DATASET`, default `./data/nvda.csv`). |
| `MARKET_API_URL` | empty | Central base URL without `/v1` (replay). |
| `MARKET_API_TOKEN` | empty | Individual bearer token (replay). Secret. |
| `SESSION_ID` | empty | Exact instructor session id (replay). |
| `POLL_SECONDS` | `5` | Fallback poll interval; the server's `poll_seconds` wins. |
| `BARS_LIMIT` | `750` | Integer between 1 and 1500. |
| `EVIDENCE_PATH` | `/evidence` | Persistent evidence directory (named volume). |
| `MODELS_DIR` | `/models` | Local model registry (named volume). |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | MLflow server. |
| `SLACK_WEBHOOK_URL` | empty | Alertmanager Slack webhook. Secret, runtime only. |
| `APP_IMAGE`, `APP_VERSION` | `nvda-app`, `dev` | Image name/tag for the local build (set `APP_IMAGE=ghcr.io/m-ayan-asif/nvda-22i-1097` to tag for the registry). |
| `GRAFANA_ADMIN_USER`, `GRAFANA_ADMIN_PASSWORD` | `admin`, `admin` | Grafana admin login; change these outside the lab. |
| `*_PORT`, `*_VERSION`, `PROMETHEUS_RETENTION` | see `compose.yaml` | Host ports, pinned image versions, TSDB retention (30d). |
| `MOCK_SCENARIO`, `MOCK_AUTO_SECONDS` | `clean`, `10` | mock-api behaviour (`make dev` only). |

## Security and secret hygiene

- `.env` is git-ignored, and `.env.example` contains no real values. CI's `secret-scan` job greps tracked files for
  Slack webhooks, PATs and long bearer tokens.
- The market token is held only in `Settings` (its `repr` is redacted). It is not written to logs, JSONL evidence,
  `/prediction/latest`, `/agent/status`, metrics or dashboards.
- The Slack webhook only reaches Alertmanager, through a file written at startup (see above).
- No registry secrets are stored, because GHCR uses the workflow's `GITHUB_TOKEN`. The app container runs as the
  non-root user `app`.
- During replay the only market data source is the central API. No external market-data requests are made.

## Commercial limitations

- **Uncertainty:** next-day direction for a single stock is close to random. The validated balanced accuracy is
  about 0.50, and accuracy above 0.5 mostly reflects NVDA's up-drift in the sample. The only measurable skill is a
  small Brier improvement (about 1–3 %) over a naive base-rate baseline, so probabilities sit close to 0.5 by design.
  A single forecast carries almost no information.
- **Data availability:** the model sees only daily OHLCV bars for one ticker (no news, fundamentals, intraday data
  or other assets) and only what the central API currently exposes. Gaps, invalid bars or late data lead to
  abstention (`INVALID_DATA`) or to fallback models.
- **Drift:** market regimes change. Drift detection is statistical and lagged: retraining needs at least 5 new
  labels, and volume shifts take several bars to register. Thresholds were calibrated on 2013–2018 data only, so the
  model can be wrong for an extended period before it adapts.
- **No guarantee of returns:** historical, simulated or replay performance does not predict future results.
  Transaction costs, slippage and position sizing are not modelled.
- **Not investment advice:** this is an educational MLOps exercise. Its outputs are not recommendations to buy or
  sell any security.

## Known limitations

- The design has a single app process and one SQLite writer. It is not horizontally scalable, and no Kubernetes
  deployment is provided.
- `evidence/mlflow_runs.json` was exported from the development-time local MLflow file store. Runs created by the
  deployed stack live in the `mlflow` volume (UI :5000) and are not exported automatically.
- The first promotion in `evidence/promotion_record.json` shows an MLflow alias error, which a re-run fixed. The
  local registry (`current.json`) is the authoritative source for the serving model.
- Offline mode makes exactly one local prediction and never exercises submission. The full replay loop is
  demonstrated against our own mock (`make dev`), which may differ from the instructor server in edge cases.
- Grafana keeps the default `admin`/`admin` credentials unless they are overridden in `.env`.
