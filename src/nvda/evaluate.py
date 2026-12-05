"""Walk-forward model selection: ``python -m nvda.evaluate [--dataset PATH] [--out PATH]``.

Design: labeled rows are split into consecutive test blocks of ``BLOCK`` rows.
For each block the candidate is fit on (at most) the ``policy.TRAIN_WINDOW``
labeled rows immediately before the block (min ``MIN_TRAIN`` rows), and scored on
the block. Row i-1's label is resolved by the close of row i, so a model fit on
rows < block_start uses only information available at block_start.

The reference is the instructor's causal baseline evaluated per row: UP fraction
of the last ``policy.BASELINE_WINDOW`` labels resolved by time t, clipped.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss

from nvda import policy
from nvda.data import frame_to_bars, load_dataset
from nvda.features import FEATURE_COLUMNS, training_frame
from nvda.model import make_model
from nvda.timeutil import utc_now_iso
from nvda.validation import validate_bars

BLOCK = 60
MIN_TRAIN = 250

CANDIDATES: list[dict] = (
    [{"kind": "logreg", "C": c} for c in (0.001, 0.01, 0.05, 0.1, 1.0)]
    + [{"kind": "hgb", "max_depth": 2, "max_iter": 100, "learning_rate": 0.03, "min_samples_leaf": 50,
        "l2_regularization": 1.0}]
)
# simplicity rank used for tie-breaks (lower = simpler / more regularised)
_SIMPLICITY = {"baseline": 0, "logreg": 1, "hgb": 2}


def name_of(params: dict) -> str:
    if params["kind"] == "logreg":
        return f"logreg_C{params['C']}"
    if params["kind"] == "hgb":
        return "hgb_d2"
    return params["kind"]


def causal_baseline(y: np.ndarray) -> np.ndarray:
    """p[i] = clip(mean(y[i-W:i])) with W=BASELINE_WINDOW; 0.5 when no labels yet."""
    lo, hi = policy.BASELINE_CLIP
    out = np.empty(len(y))
    for i in range(len(y)):
        past = y[max(0, i - policy.BASELINE_WINDOW):i]
        out[i] = min(max(past.mean(), lo), hi) if len(past) else 0.5
    return out


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    pred = (p > 0.5).astype(int)
    m = {
        "n": int(len(y)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(set(y)) > 1 else None,
        "coverage": 1.0,
        "mean_p_up": float(p.mean()),
    }
    return m


def walk_forward(X: pd.DataFrame, y: pd.Series) -> tuple[dict, list[dict]]:
    yv = y.to_numpy()
    n = len(yv)
    starts = list(range(MIN_TRAIN, n, BLOCK))
    base_all = causal_baseline(yv)
    test_idx = np.concatenate([np.arange(s, min(s + BLOCK, n)) for s in starts])
    preds: dict[str, np.ndarray] = {"baseline": base_all[test_idx]}
    for params in CANDIDATES:
        out = []
        for s in starts:
            lo = max(0, s - policy.TRAIN_WINDOW)
            est = make_model(params)
            est.fit(X.iloc[lo:s], yv[lo:s])
            out.append(est.predict_proba(X.iloc[s:min(s + BLOCK, n)])[:, 1])
        preds[name_of(params)] = np.clip(np.concatenate(out), *policy.PROB_CLIP)
    y_test = yv[test_idx]
    results = {k: metrics(y_test, v) for k, v in preds.items()}
    b = results["baseline"]["brier"]
    for k, r in results.items():
        r["brier_skill_vs_baseline"] = float(1 - r["brier"] / b) if b > 0 else None
    # per-block Brier for stability reporting
    blocks = []
    pos = 0
    for s in starts:
        e = min(s + BLOCK, n)
        sl = slice(pos, pos + (e - s))
        blocks.append({"start": X.index[s], "end": X.index[e - 1], "n": e - s,
                       **{k: float(np.mean((v[sl] - y_test[sl]) ** 2)) for k, v in preds.items()}})
        pos += e - s
    return results, blocks


def choose(results: dict) -> tuple[dict, str]:
    base = results["baseline"]["brier"]
    ranked = sorted(
        CANDIDATES,
        key=lambda p: (round(results[name_of(p)]["brier"], 4), _SIMPLICITY[p["kind"]], p.get("C", 0)),
    )
    best = ranked[0]
    if results[name_of(best)]["brier"] < base:
        return best, (f"{name_of(best)} has the lowest walk-forward mean Brier "
                      f"({results[name_of(best)]['brier']:.5f}) and beats the baseline ({base:.5f}).")
    reg = {"kind": "logreg", "C": 0.001}
    return reg, (f"No candidate beat the causal baseline (baseline Brier {base:.5f}, best candidate "
                 f"{name_of(best)} {results[name_of(best)]['brier']:.5f}); choosing the most-regularised "
                 "logistic regression (C=0.001), whose probabilities stay close to the base rate.")


def _log_mlflow(results: dict, chosen: dict, out_path: Path, data_md5: str | None) -> str | None:
    try:
        import mlflow

        from nvda.train import _enable_file_store, resolve_tracking_uri

        mlflow.set_tracking_uri(_enable_file_store(resolve_tracking_uri(Path(os.environ.get("MODELS_DIR", "runtime/models")))))
        mlflow.set_experiment("nvda-model-selection")
        with mlflow.start_run(run_name="walk-forward-selection") as run:
            mlflow.set_tags({"data_version": data_md5 or "unknown", "chosen": name_of(chosen)})
            mlflow.log_params({"block": BLOCK, "min_train": MIN_TRAIN, "train_window": policy.TRAIN_WINDOW,
                               "n_features": len(FEATURE_COLUMNS), "chosen": name_of(chosen)})
            for name, r in results.items():
                for k in ("brier", "log_loss", "accuracy", "balanced_accuracy", "brier_skill_vs_baseline"):
                    if r.get(k) is not None:
                        mlflow.log_metric(f"{name}.{k}", r[k])
            mlflow.log_artifact(str(out_path))
            return run.info.run_id
    except Exception as exc:  # never fail selection because MLflow is unavailable
        print(f"[evaluate] MLflow logging skipped: {exc}")
        return None


def dvc_md5(dataset: Path) -> str | None:
    p = Path(str(dataset) + ".dvc")
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        line = line.strip().lstrip("- ")
        if line.startswith("md5:"):
            return line.split(":", 1)[1].strip()
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=os.environ.get("DATASET_PATH", "data/nvda.csv"))
    ap.add_argument("--out", default="evidence/model_selection.json")
    a = ap.parse_args(argv)
    raw = load_dataset(a.dataset)
    vr = validate_bars(frame_to_bars(raw), None)
    X, y, dates, through = training_frame(vr.valid)
    results, blocks = walk_forward(X, y)
    chosen, reason = choose(results)
    out = {
        "generated_at": utc_now_iso(),
        "dataset": str(a.dataset),
        "dvc_md5": dvc_md5(Path(a.dataset)),
        "n_rows_valid": int(vr.n_valid),
        "n_labeled": len(dates),
        "labeled_range": [dates[0], dates[-1]],
        "trained_through": through,
        "design": {"scheme": "walk-forward, rolling train window", "block": BLOCK, "min_train": MIN_TRAIN,
                   "train_window": policy.TRAIN_WINDOW, "n_blocks": len(blocks),
                   "baseline": "causal per-row UP fraction of last 60 resolved labels, clipped [0.05,0.95]",
                   "prob_clip": list(policy.PROB_CLIP)},
        "features": FEATURE_COLUMNS,
        "candidates": {name_of(p): p for p in CANDIDATES},
        "results": results,
        "blocks": blocks,
        "chosen": {"name": name_of(chosen), "params": chosen, "reason": reason},
    }
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    run_id = _log_mlflow(results, chosen, path, out["dvc_md5"])
    out["mlflow_run_id"] = run_id
    path.write_text(json.dumps(out, indent=2))
    for k, r in results.items():
        print(f"{k:16s} brier={r['brier']:.5f} skill={r['brier_skill_vs_baseline']:+.4f} "
              f"acc={r['accuracy']:.3f} bacc={r['balanced_accuracy']}")
    print("CHOSEN:", reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
