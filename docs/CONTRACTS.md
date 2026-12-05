# Internal module contracts (shared by all step agents)

Source of truth for the external contract is the lab README
(`../mlops_fall_26_open_lab/README.md`, sibling of this repo). This file fixes
the **internal** interfaces so parallel step agents produce compatible code.
If you must change a signature, update this file in the same change and say so
in your report.

Conventions
- Python 3.12, package `nvda` under `src/nvda/`; tests under `tests/` (pytest, `pythonpath=src`).
- Dates are ISO strings `YYYY-MM-DD` everywhere at module boundaries. Timestamps: RFC3339 UTC with `Z`
  via `nvda.timeutil.utc_now_iso()`.
- All thresholds come from `nvda.policy` (frozen constants). Never read thresholds from env.
- Never log the bearer token. Never write `SLACK_WEBHOOK_URL` anywhere.
- Do **not** run `git commit`; the orchestrator commits after verification.
- Dependencies are in `pyproject.toml`; add with `uv add <pkg>` only if truly needed and report it.

## Runtime layout (inside container)
```
DATASET_PATH            dev CSV (raw multi-ticker or NVDA-only both accepted)
EVIDENCE_PATH/          predictions.jsonl, agent_events.jsonl, agent_receipts.jsonl
EVIDENCE_PATH/state.db  SQLite state store
EVIDENCE_PATH/snapshots/<session_id>/<event_id>.json   raw received bars responses
MODELS_DIR/<version>/model.joblib + meta.json ; MODELS_DIR/current.json (atomic pointer)
```

## Modules

### `nvda.config`
`Settings` (frozen dataclass): roll_no, data_mode ("offline"|"replay"), dataset_path, market_api_url,
market_api_token, session_id, poll_seconds:float, bars_limit:int, evidence_path:Path, models_dir:Path,
mlflow_tracking_uri:str|None.
`load_settings(env=os.environ) -> Settings`; `class ConfigError(Exception)`;
`Settings.validate_replay()` raises ConfigError listing missing ROLL_NO/MARKET_API_URL/MARKET_API_TOKEN/SESSION_ID.
`Settings.redacted() -> dict` (token replaced by "***").

### `nvda.timeutil`
`utc_now_iso() -> str`, `parse_utc(s) -> datetime`.

### `nvda.data`  (step 1)
`load_dataset(path) -> pd.DataFrame` columns exactly `date,open,high,low,close,volume`; filters `Name == "NVDA"` if a
`Name` column exists; sorted by date; does NOT drop invalid rows (validation does).
`frame_to_bars(df) -> list[dict]`, `bars_to_frame(bars) -> DataFrame`.
`canonical_json(bars) -> str` and `canonical_sha256(bars) -> str | None` per README (stable sort by date, sort_keys,
compact separators, ensure_ascii=False, allow_nan=False; None on serialization failure).

### `nvda.validation`  (step 1)
`@dataclass Issue(date: str|None, rule: str, detail: str)`
`@dataclass ValidationResult(valid: DataFrame, issues: list[Issue], latest_valid: bool, n_received: int, n_valid: int)`
`validate_bars(bars: list[dict], as_of: str | None) -> ValidationResult`
Rules: required keys; date valid ISO; numbers finite (not bool/str/None); prices > 0; low <= open,close <= high; low<=high;
volume integer >= 0 (reject fractional/neg/bool); dates strictly increasing after dedupe; duplicate date with identical
values -> keep one (issue rule `duplicate_identical`, non-fatal); conflicting duplicates -> both dropped (`duplicate_conflict`);
last date must equal `as_of` when as_of given (`as_of_mismatch` -> latest_valid False).
`latest_valid` = the as_of bar exists and passed.

### `nvda.history`  (step 1)
`merge_history(base: DataFrame, snapshot_valid: DataFrame, snapshot_dates: set[str]) -> DataFrame`
Snapshot is authoritative for every date it covers (repairs replace; a now-invalid covered date is removed);
base rows outside snapshot coverage retained. Output sorted, unique dates.

### `nvda.features`  (step 2)
`FEATURE_COLUMNS: list[str]`
`build_features(df) -> DataFrame` (index = date; row t uses only rows <= t).
`build_labels(df) -> Series` (label[t]=1 if close[t+1] > close[t] else 0; last row NaN).
`training_frame(df) -> tuple[X, y, dates, trained_through]` (only rows with label & complete features;
`trained_through` = date of the latest row whose data was used, i.e. the next-day close date of the last labeled row).

### `nvda.model`  (step 2)
`class BaselineModel` (historical UP fraction over policy.BASELINE_WINDOW, clipped) with sklearn-like `fit/predict_proba`.
`make_model(params: dict | None = None)` -> the chosen estimator (Pipeline).
`predict_proba_up(model, X_row: DataFrame) -> float` (finite, clipped to policy.PROB_CLIP).

### `nvda.train`  (step 2) — CLI `python -m nvda.train [--dataset PATH] [--reason TEXT]`
`@dataclass Candidate(version, artifact_path, model_sha256, trained_through, data_sha256, data_version, metrics: dict,
holdout_metrics: dict, mlflow_run_id: str|None, params: dict)`
`train_candidate(history: DataFrame, models_dir: Path, reason: str, data_version: str | None) -> Candidate`
Writes `models_dir/<version>/model.joblib` + `meta.json`; logs MLflow run (tracking URI from settings; falls back to local
`file:` store if server unreachable; never raises because MLflow is down). Holdout = last policy.GATE_HOLDOUT labeled rows,
evaluated with a model fit on rows before the holdout; the saved artifact is refit on all rows (same params).
`evaluate.py`: walk-forward comparison script; writes `evidence/model_selection.json`.

### `nvda.registry`  (step 3)
`@dataclass ServingModel(version, model, sha256, trained_through, kind: "champion"|"previous"|"baseline-fallback")`
`ModelRegistry(models_dir)`: `current() -> dict|None`, `load_serving() -> ServingModel` (chain champion -> previous ->
baseline-fallback built from history), `promote(candidate) -> ServingModel` (atomic pointer swap, keeps previous),
`history() -> list[dict]`. Promotion also sets MLflow alias `champion` when available (best effort).
Step-3 additions: `ServingModel` also has `feature_columns, artifact_path, meta` (defaults); `load_serving(history_df=None)`
raises `ModelUnavailable` if nothing loads and no history; `promote()` raises `PromotionError` (pointer kept);
`rollback()`; `load_version(version, kind)`; `last_load_errors` list; `ModelRegistry(models_dir, mlflow_tracking_uri=None)`.
meta.json must contain `model_sha256` (sha of model.joblib).

### `nvda.gate`  (step 3)
`@dataclass GateResult(passed: bool, criteria: dict, candidate: dict, incumbent: dict, baseline: dict, reasons: list[str])`
`quality_gate(candidate: Candidate, incumbent: ServingModel | None, history: DataFrame, *, holdout=None) -> GateResult`
(uses `candidate.holdout_metrics["brier"]` only if its `start/end/n` equal the gate holdout, else `holdout_mismatch`; without start/end it scores the artifact on the gate holdout. Unscorable real incumbent -> fail `incumbent_unscorable`. `GateResult.to_dict()` for evidence).

### `nvda.drift`  (step 4)
`@dataclass DriftResult(detected: bool, actionable: bool, statistics: dict, thresholds: dict, window: dict, reasons: list[str])`
`check_drift(history: DataFrame, trained_through: str, settled: list[dict], last_alert_event_index: int | None,
event_index: int) -> DriftResult`

Step-4 notes: `DriftResult.to_dict()`; `baseline_prob_at(history, as_of)`; new policy constant
`VOLUME_RECENT_WINDOW`; `VOLUME_SHIFT_Z` is now a shift in reference-std units (calibration in DECISIONS.md).

### `nvda.store`  (step 4) — SQLite (WAL) at EVIDENCE_PATH/state.db
Tables: `decisions(session_id, event_id, payload_json, status, receipt_json, created_at, UNIQUE(session_id,event_id))`,
`history(date PRIMARY KEY, open, high, low, close, volume)`, `settled(session_id, event_id, as_of, target_date, probability_up, label, brier)`,
`outbox(evidence_id UNIQUE, session_id, payload_json, receipt_json, attempts, last_error)`, `kv(key PRIMARY KEY, value_json)`.

### `nvda.client`  (step 4)
`MarketClient(base_url, token, timeout)`: `get_session()`, `get_bars(limit)`, `post_prediction(payload)`,
`post_agent_event(payload)` returning `Result(http_status|None, body|None, error|None, retry_after|None)` (`.ok`, `.retryable`);
`send_with_retry(fn, deadline_utc, on_attempt=None, *, max_attempts=None)` honoring deadline (-2 s) & Retry-After (cap 5 s)
for 429/5xx/transport; no retry for 401/403/409/413/422. Client is sync: call from async via `asyncio.to_thread`.

### `nvda.evidence`  (step 4)
`JsonlLog(path).append(obj)` (fsync), `AgentTrace` writes agent_events.jsonl and enqueues central evidence (replay only),
`EvidenceOutbox` background worker posting to /v1/agent-events until evidence_deadline_utc; writes agent_receipts.jsonl.
Evidence payload capped < 64 KiB; evidence_id <= 128 chars, deterministic `{event_id or 'session'}-{action}-{seq}`.

### `nvda.agent`  (step 4)
`Agent(settings, registry, store, client|None, metrics)`; `async run()` phase machine; `status() -> dict` for /agent/status
with fields `roll_no,last_event_id,state,last_action,model_version,drift_detected,last_receipt_id`.
States: STARTING, CONFIG_ERROR, OFFLINE_READY, WAITING, PROCESSING, SUBMITTED, CLOSED, FINISHED, ERROR.
Offline mode: one local prediction for the last CSV bar (logged, never submitted). Retraining in a child process.
Step-4 actual: `Agent(settings, registry=None, store=None, client=None, metrics=nvda.metrics, *, transport=None,
poll_interval=None, use_process=True, outbox_interval=None)`; `Agent.from_settings(settings, **kw)`, `build_agent(settings)`,
`async run()`, `stop()`, `status()`, `latest_payload` (property), `is_ready()`. CLI: `python -m nvda.agent train`
(visible history from state.db merged over the dev CSV -> train -> gate -> promote) and `python -m nvda.agent run`.
Details in docs/AGENT.md.

### `nvda.metrics`  (step 3)
Prometheus objects (default registry): `nvda_predictions_total{status}`, `nvda_data_validation_failures_total`,
`nvda_drift_detected`, `nvda_model_retrains_total{outcome}`, `nvda_prediction_latency_seconds`,
`nvda_submission_failures_total`, plus `nvda_fallback_active`, `nvda_model_info{version,sha}`, `nvda_drift_statistic{name}`,
`nvda_rolling_brier{model}`, `nvda_evidence_outbox_pending`, `nvda_agent_last_poll_timestamp_seconds`.

### `nvda.api`  (step 3) — `create_app(settings=None) -> FastAPI`, app object `nvda.api:app`
`/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status`. Lifespan starts the agent task.
`create_app(settings=None, agent=None, start_agent=True)`. Agent construction: `nvda.agent.build_agent(settings)` if defined,
else `Agent.from_settings(settings)`. API reads `agent.status()`, `agent.latest_payload` (dict|None or callable),
optional `agent.is_ready()` (else ready = model_version not None and state not in STARTING/CONFIG_ERROR/ERROR),
optional `agent.stop()`. Metrics helpers: `metrics.set_model_info(version, sha, kind)`, `record_prediction`, `record_retrain`.
Entrypoint: `uvicorn nvda.api:app --host 0.0.0.0 --port 8000`.

### `mock/mock_server.py`  (step 5) — FastAPI app `mock.mock_server:app`, port 9000
Implements the v1 instructor contract with scenarios (env `MOCK_SCENARIO`): clean, malformed, repair, vol_shock,
volume_shock, flaky. Admin endpoints `POST /admin/advance`, `POST /admin/reset` for tests. Auto-advance via `MOCK_AUTO_SECONDS`.
