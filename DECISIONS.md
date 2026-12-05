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

## Model selection (step 2)
**Features** (`nvda.features`, 15 columns, row t uses rows <= t only): log returns over 1/2/5/10/20 sessions; rolling std of
1-day log returns over 5/10/20; vol ratio 5/20; log1p(volume) z-score vs its 20-session mean/std; (high-low)/close;
(close-open)/close; close/MA10-1, close/MA20-1; overnight gap log(open_t/close_{t-1}). All are ratios/log-ratios/z-scores, so
they are invariant to the price level and split adjustment (tested) and stay comparable between 2013 (~$12) and 2018 (~$230)
and in replay. Invalid rows are dropped by validation before features; windows run over consecutive *valid* rows.
Labels: `y_t = 1 if close_{t+1} > close_t else 0` (ties DOWN), last row unlabeled. `trained_through` = date of the
next-session close that resolved the last labeled row (<= last visible date; tested).

**Candidates:** instructor baseline (UP fraction of last 60 resolved labels, clipped [0.05,0.95], evaluated causally per row);
StandardScaler -> clip z-scores to +-3 -> LogisticRegression with C in {0.001,0.01,0.05,0.1,1}; HistGradientBoosting (depth 2, 100 iters, lr 0.03,
min_samples_leaf 50, l2 1.0).

**Walk-forward design** (`python -m nvda.evaluate`, evidence/model_selection.json, MLflow experiment `nvda-model-selection`):
1238 labeled rows (2013-03-11..2018-02-06); first 250 rows warm-up; 17 consecutive test blocks of 60 rows; before each block
the model is refit on the <=750 (TRAIN_WINDOW) labeled rows immediately preceding it (rolling window), so every test
prediction uses only labels resolved by its date. Probabilities clipped to PROB_CLIP. 988 test predictions, coverage 1.0.

| model | mean Brier | skill vs baseline | log-loss | accuracy | balanced acc | mean p_up |
|---|---|---|---|---|---|---|
| baseline | 0.2512 | +0.0000 | 0.6957 | 0.507 | 0.483 | 0.548 |
| **logreg C=0.001** | **0.2478** | **+0.0134** | 0.6888 | 0.545 | 0.500 | 0.529 |
| logreg C=0.01 | 0.2492 | +0.0080 | 0.6916 | 0.533 | 0.503 | 0.540 |
| logreg C=0.05 | 0.2518 | -0.0024 | 0.6971 | 0.527 | 0.502 | 0.547 |
| logreg C=0.1 | 0.2529 | -0.0069 | 0.6995 | 0.523 | 0.499 | 0.549 |
| logreg C=1 | 0.2561 | -0.0196 | 0.7065 | 0.500 | 0.478 | 0.551 |
| HGB depth 2 | 0.2553 | -0.0161 | 0.7044 | 0.514 | 0.494 | 0.541 |

**Decision:** `DEFAULT_PARAMS = {"kind": "logreg", "C": 0.001}` (lowest mean Brier; also the simplest/most regularised
learner; beat the baseline in 16 of 17 blocks). Less regularisation and the tree model are monotonically worse: the
features carry essentially no exploitable directional signal and extra capacity just fits noise.

**Robustness: z-score clipping (added after a mock-replay finding).** Under a x3 volatility shock the unclipped LR
extrapolated linearly from out-of-range features to p_up ~0.79 (0.67 after the agent's shrink), costing Brier vs a ~0.53
baseline. `model.ClipTransformer` now clips standardised features to +-3 (`Z_CLIP`) before the LR. Walk-forward mean
Brier of the selected model: 0.247829 before vs 0.247836 after (+0.000007, inside the 0.0005 acceptance tolerance); the
less-regularised LRs improved by 0.0003-0.0008. Test `test_extreme_features_are_clipped`: a x10 feature row gives
p ~0.50 for the default model, and for C=1 clipping gives 0.79 instead of 0.997 without it. Models retrained:
v1 `nvda-20161230-33dda496`, v2 champion `nvda-20180207-1ac72ff1` (holdout Brier 0.2438 vs baseline 0.2498, balanced acc 0.50).

**Honest limitation:** the gain (~1.4% Brier skill) comes mostly from *calibration*, not from direction skill: the
heavily-shrunk LR produces probabilities close to the long-run (750-row) UP rate with small feature-driven tilts, which is
less noisy than the 60-row baseline. Balanced accuracy is ~0.50, i.e. next-day direction is close to unpredictable from
OHLCV. Expected live skill is small and can be negative in regime shifts; that is why the gate (step 3) compares every
candidate with the baseline on a holdout and the system can fall back to the baseline.
Stated plainly: holdout balanced accuracy is ~0.50 (v1 and v2 manifests: 0.50), so the deployed model is close to a
*calibrated constant* forecast. Its Brier skill comes from calibration, not discrimination. This is the honest result for
next-day direction from OHLCV, and it is exactly what the instructor's Brier-vs-baseline scoring rewards (a lower mean
Brier than the 60-label clipped base rate), so we do not dress it up as directional skill.

**Training runs** (`nvda.train`, MLflow experiment `nvda-training`, local file store `runtime/mlruns`, exported to
evidence/mlflow_runs.json via `scripts/export_mlflow_runs.py`): `initial-v1` (DVC v1, bars <= 2016-12-30) and `data-v2`
(full DVC v2, md5 42b76342...). Version name `nvda-<trained_through YYYYMMDD>-<sha256[:8]>`: content-addressed, so it is
stable for identical inputs and unique otherwise. MLflow 3 refuses `file:` stores unless `MLFLOW_ALLOW_FILE_STORE=true`;
`nvda.train` sets it only for the local fallback store, and never raises if MLflow fails.
Each training run also creates a version of the registered model `nvda-direction` (best effort; source = the run's
`model.joblib`), and promotion sets its `champion` alias. Deployed artifacts are copied to `evidence/models/<version>/`
(model.joblib + meta.json, hash-checked); the manifests' `model_path` points there and `runtime_model_path` keeps the
`MODELS_DIR` path. The promotion pointer is exported to `evidence/promotion_record.json`.

## Drift detection (`nvda.drift`, step 4)
**Method.** Data drift compares the last `DRIFT_RECENT_WINDOW`=20 valid bars with a reference of up to
`DRIFT_REFERENCE_WINDOW`=250 valid bars ending at the serving model's `trained_through` and strictly before the recent
window (no overlap). Three statistics, any one triggers:
- volatility ratio = std(recent log returns)/std(reference log returns), drift if > `VOL_RATIO_HIGH`=2.0 or < `VOL_RATIO_LOW`=0.35;
- log-volume shift = |mean log1p(volume) over the last `VOLUME_RECENT_WINDOW`=10 bars - reference mean| / reference std,
  drift if > `VOLUME_SHIFT_Z`=2.0 (shift in reference-std units);
- two-sample KS test of recent vs reference log returns, drift if p < `KS_PVALUE`=0.01.

Performance/bias drift: rolling Brier of the last 20 *matured* PREDICTED records vs the instructor-rule baseline
(UP rate of the previous 60 valid labels, clipped [0.05,0.95]) on the same events; drift if model Brier > baseline
Brier + `PERF_BRIER_MARGIN`=0.05. Requires `PERF_MIN_SETTLED`=10 settled records.
**Sample requirements:** data drift needs >= `DRIFT_MIN_RECENT`=10 recent and >= 60 reference bars; below that each
statistic is reported `insufficient` and cannot trigger (DRIFT_CHECK outcome `INSUFFICIENT_DATA`). Drift only sees
validated history, so malformed rows are a data-quality issue (VALIDATE/INVALID_DATA), never drift evidence.

**Calibration (dev CSV, rolling every trading day 2014-01-02..2018-02-07, 959 days, reference ending at that day).**
First draft (VOL_RATIO_LOW 0.5, volume z with standard error std/sqrt(n), threshold 3) fired on 6.3% of days from
the volatility ratio alone and the SE-based volume z fired on **28.9%** of days (daily volume is strongly autocorrelated,
so std/sqrt(n) is far too small). Changes: volume shift measured in reference-std units over the last 10 bars
(clean q95=1.44, q99=2.36 -> threshold 2.0: 1.6% of days); VOL_RATIO_LOW 0.5 -> 0.35 (clean q01 = 0.39; calm
periods are not harmful to a calibrated model). Final: **detected on 4.8% of days (46/959)**; per statistic
vol_ratio 29, volume_shift 15, KS 11 days; with edge-triggering + cooldown only **13 actionable alerts in 959 days
(~3.4/year)**. Mock: `clean` 30 events -> 0 detections; `vol_shock` (x3 returns from event 10) -> detected at event 10
(delay 0); `volume_shock` (x5 volume from event 10) -> detected at event 16 (delay 6, the 10-bar mean needs ~7
shocked bars). The vol_shock detection -> retrain path is asserted in tests/test_agent.py::test_vol_shock_triggers_retrain_and_gate.

## Reaction to drift (`nvda.agent`, step 4)
- **Edge-triggered:** `actionable = detected and (no active alert or >= DRIFT_COOLDOWN_EVENTS=5 events since the last
  actionable alert)`. The alert re-arms when a check is clean. A persistent shift therefore retrains at most every 5
  events, which matches `RETRAIN_MIN_NEW_LABELS`=5 new labels per retrain.
- **Immediate mitigation:** while the alert is active, the served probability is shrunk toward the baseline,
  `p = 0.5*p_model + 0.5*p_baseline` (`DRIFT_SHRINK_WEIGHT`), recorded in PREDICT details (p_model, p_baseline, weight,
  p_final). Shrinkage stops when a candidate trained on post-shift data is promoted or drift disappears. We never
  abstain for drift alone (DRIFT_UNSAFE unused): a shrunk forecast scores better than an abstention (Brier 1.0).
- **Mandatory retrain:** every actionable alert records RETRAIN_REQUESTED (details: trigger DRIFT_CHECK evidence_id,
  label counts) and starts training in the background (ProcessPoolExecutor(1, spawn) so polling/submission never
  block; falls back to a thread if the pool cannot start). TRAIN details carry data version
  (`history-sha256:<canonical hash of the visible history>`), data_sha256, label cutoff (= trained_through) and the
  MLflow run id; QUALITY_CHECK carries `GateResult.to_dict()`; PROMOTE carries old/new version+sha and
  `serving_verified` (reloaded artifact sha == candidate sha); REJECT keeps the incumbent.
- **Blocked / resume:** if labeled rows < `MIN_TRAIN_ROWS` or new labels since the incumbent's cutoff <
  `RETRAIN_MIN_NEW_LABELS`, RETRAIN_REQUESTED is recorded with outcome BLOCKED and the counts, `retrain_pending` is
  persisted in SQLite and `nvda_model_retrains_total{outcome="blocked"}` increments once; every later OPEN event
  re-checks and resumes automatically (outcome STARTED, `resumed: true`, same trigger evidence id). A request that
  arrives while a retrain runs is QUEUED the same way. One retrain at a time.
- **Bootstrap:** when the registry has no champion at startup, a model is trained on the dev CSV (+ stored history)
  and promoted without an incumbent comparison (there is none; serving the baseline-fallback would be the only
  alternative). The gate is still run and recorded (QUALITY_CHECK outcome `RECORDED_BOOTSTRAP`).
- **Warm-up:** WAITING bars are validated and merged; if they extend the champion's cutoff by >= 5 labels a
  session-level (event_id null) retrain is requested.
- **Validation metric:** `nvda_data_validation_failures_total` increments by the number of failing bar issues per
  snapshot (summary rules `as_of_mismatch`, `latest_invalid`, `not_ascending` and harmless `duplicate_identical` excluded).
