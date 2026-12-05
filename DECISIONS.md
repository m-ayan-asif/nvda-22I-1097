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
StandardScaler+LogisticRegression with C in {0.001,0.01,0.05,0.1,1}; HistGradientBoosting (depth 2, 100 iters, lr 0.03,
min_samples_leaf 50, l2 1.0).

**Walk-forward design** (`python -m nvda.evaluate`, evidence/model_selection.json, MLflow experiment `nvda-model-selection`):
1238 labeled rows (2013-03-11..2018-02-06); first 250 rows warm-up; 17 consecutive test blocks of 60 rows; before each block
the model is refit on the <=750 (TRAIN_WINDOW) labeled rows immediately preceding it (rolling window), so every test
prediction uses only labels resolved by its date. Probabilities clipped to PROB_CLIP. 988 test predictions, coverage 1.0.

| model | mean Brier | skill vs baseline | log-loss | accuracy | balanced acc | mean p_up |
|---|---|---|---|---|---|---|
| baseline | 0.2512 | +0.0000 | 0.6957 | 0.507 | 0.483 | 0.548 |
| **logreg C=0.001** | **0.2478** | **+0.0135** | 0.6888 | 0.545 | 0.501 | 0.530 |
| logreg C=0.01 | 0.2497 | +0.0061 | 0.6932 | 0.528 | 0.499 | 0.541 |
| logreg C=0.05 | 0.2526 | -0.0056 | 0.7000 | 0.516 | 0.491 | 0.548 |
| logreg C=0.1 | 0.2538 | -0.0101 | 0.7027 | 0.516 | 0.492 | 0.549 |
| logreg C=1 | 0.2564 | -0.0208 | 0.7088 | 0.505 | 0.483 | 0.551 |
| HGB depth 2 | 0.2553 | -0.0161 | 0.7044 | 0.514 | 0.494 | 0.541 |

**Decision:** `DEFAULT_PARAMS = {"kind": "logreg", "C": 0.001}` (lowest mean Brier; also the simplest/most regularised
learner; beat the baseline in 16 of 17 blocks). Less regularisation and the tree model are monotonically worse: the
features carry essentially no exploitable directional signal and extra capacity just fits noise.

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
