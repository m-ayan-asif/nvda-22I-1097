"""Frozen decision policy. Every threshold the system decides with lives here.

These are code constants on purpose: the README forbids runtime settings from
overriding decision criteria during replay. Rationale is in DECISIONS.md.
Step agents may tune values during development (with evidence in DECISIONS.md);
after the 240-minute freeze nothing here changes.
"""

SYMBOL = "NVDA"
SCHEMA_VERSION = "1.0"

# ---- Baseline (matches instructor's disclosed scoring baseline) -------------
BASELINE_WINDOW = 60          # last N valid labeled transitions
BASELINE_CLIP = (0.05, 0.95)

# ---- Training ----------------------------------------------------------------
TRAIN_WINDOW = 750            # most recent valid labeled rows used for fitting
MIN_TRAIN_ROWS = 250          # below this, training is BLOCKED (insufficient data)
RANDOM_SEED = 1097

# ---- Prediction ----------------------------------------------------------------
MIN_FEATURE_HISTORY = 30      # valid bars needed to compute features for as_of
PROB_CLIP = (0.01, 0.99)      # never submit 0/1 certainty

# ---- Drift / bias detection ----------------------------------------------------
DRIFT_REFERENCE_WINDOW = 250  # valid bars ending at the model's trained_through
DRIFT_RECENT_WINDOW = 20      # most recent valid bars
DRIFT_MIN_RECENT = 10         # minimum recent bars before data drift is evaluated
VOL_RATIO_HIGH = 2.0          # recent/ref std of log returns
VOL_RATIO_LOW = 0.35         # calibrated on dev CSV (DECISIONS.md "Drift detection")
VOLUME_RECENT_WINDOW = 10     # most recent valid bars for the log-volume shift
VOLUME_SHIFT_Z = 2.0          # |mean recent log1p(volume) - ref mean| / ref std (shift in reference-std units)
KS_PVALUE = 0.01              # two-sample KS on log returns
PERF_MIN_SETTLED = 10         # matured predictions needed for performance drift
PERF_BRIER_MARGIN = 0.05      # rolling model Brier > baseline Brier + margin => bias alert
DRIFT_COOLDOWN_EVENTS = 5     # min events between two actionable alerts

# ---- Retraining / quality gate ---------------------------------------------------
RETRAIN_MIN_NEW_LABELS = 5    # new valid labels since incumbent trained_through
GATE_HOLDOUT = 60             # most recent labeled rows held out for the gate
GATE_MAX_DELTA_VS_INCUMBENT = 0.005   # cand Brier <= incumbent Brier + delta
GATE_MAX_DELTA_VS_BASELINE = 0.01     # cand Brier <= baseline Brier + delta

# ---- Behaviour while drift is active ------------------------------------------
# While a drift/bias alert is active (until a model trained on post-shift data is
# promoted), shrink the served probability toward the baseline:
#   p = (1 - DRIFT_SHRINK_WEIGHT) * p_model + DRIFT_SHRINK_WEIGHT * p_baseline
# Set to 0.0 to disable. Rationale in DECISIONS.md ("Reaction to drift").
DRIFT_SHRINK_WEIGHT = 0.5
