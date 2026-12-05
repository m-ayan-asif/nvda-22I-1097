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

# ---- Blend with the baseline (always on) -----------------------------------------
# Every PREDICTED probability from a trained model (champion/previous) is blended with
# the instructor-rule baseline (rolling-60 UP fraction on the current valid history):
#   p = (1 - w) * p_model + w * p_baseline
# The trained model is essentially a low-variance base-rate estimate (AUC 0.511) and
# loses to the rolling-60 baseline under a base-rate shift, while such shifts are
# mostly undetectable within 20-30 events. Rationale: DECISIONS.md ("Reaction to
# drift", "Limits of the evidence (conceptual audit)").
BASE_BLEND_WEIGHT = 0.5

# While a drift/bias alert is active (until a model trained on post-shift data is
# promoted, or drift clears) the hedge is strengthened:
#   w = max(BASE_BLEND_WEIGHT, DRIFT_SHRINK_WEIGHT)
# 0.75: after a detected shift the stale model is least trustworthy and the rolling-60
# baseline adapts fastest, but the model still contributes its variance reduction.
DRIFT_SHRINK_WEIGHT = 0.75

# ---- Shape (skewness) drift + data-quality-aware retraining (late requirement) ----
# Robust Bowley (quartile) skewness of log returns, recent vs reference window.
# Classical moment skewness was unusable: NVDA earnings-day jumps make clean-data
# false alarms 26-51%. Bowley |diff| > 0.6 gives 2.5% clean false-alarm days
# (calibration in DECISIONS.md "Shape drift and data-quality-aware retraining").
SKEW_SHIFT_MAX = 0.6
# Data quality: retraining is BLOCKED (and resumed automatically later) when too many
# recent snapshots were malformed. Large moves / gaps are only warnings (drift must retrain).
DQ_RECENT_EVENTS = 20         # events over which the invalid-snapshot ratio is measured
DQ_MAX_INVALID_RATIO = 0.25   # > 25% of recent events had validation failures -> no retrain
DQ_RECENT_ROWS = 60           # training rows inspected for suspicious prints
DQ_MAX_ABS_LOG_RETURN = 0.4   # warning only: |log return| > 0.4 (~ +49%/-33% in one session)
DQ_MAX_GAP_DAYS = 7           # calendar-day gap between consecutive valid bars (holidays <= 4)
DQ_MAX_GAPS = 1               # warning only
