"""Candidate training: ``python -m nvda.train --dataset PATH --models-dir PATH --reason TEXT``.

Version naming: ``nvda-<trained_through as YYYYMMDD>-<first 8 hex of model_sha256>``.
It is content-addressed (stable: identical data+params -> identical artifact bytes
-> same version; unique: any change in data/params changes the hash) and sorts by
training cutoff.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss

from nvda import policy
from nvda.data import canonical_sha256, frame_to_bars, load_dataset
from nvda.features import FEATURE_COLUMNS, training_frame
from nvda.model import DEFAULT_PARAMS, BaselineModel, make_model
from nvda.timeutil import utc_now_iso
from nvda.validation import validate_bars


REGISTERED_MODEL_NAME = "nvda-direction"


class InsufficientDataError(Exception):
    """Fewer than policy.MIN_TRAIN_ROWS labeled rows with complete features."""


@dataclass
class Candidate:
    version: str
    artifact_path: str
    model_sha256: str
    trained_through: str
    data_sha256: str | None
    data_version: str | None
    metrics: dict = field(default_factory=dict)
    holdout_metrics: dict = field(default_factory=dict)
    mlflow_run_id: str | None = None
    params: dict = field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _scores(y: np.ndarray, p: np.ndarray) -> dict:
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    pred = (p > 0.5).astype(int)
    return {
        "n": int(len(y)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, pc, labels=[0, 1])),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(set(y.tolist())) > 1 else None,
    }


def _causal_baseline(y: np.ndarray, start: int) -> np.ndarray:
    lo, hi = policy.BASELINE_CLIP
    out = []
    for i in range(start, len(y)):
        past = y[max(0, i - policy.BASELINE_WINDOW):i]
        out.append(min(max(float(past.mean()), lo), hi) if len(past) else 0.5)
    return np.asarray(out)


def resolve_tracking_uri(models_dir: Path, uri: str | None = None) -> str:
    """MLFLOW_TRACKING_URI if reachable (2 s probe), else a local ``file:`` store under models_dir/mlruns."""
    uri = uri if uri is not None else os.environ.get("MLFLOW_TRACKING_URI")
    fallback = (Path(models_dir) / "mlruns").resolve().as_uri()
    if not uri:
        return fallback
    scheme = urlparse(uri).scheme
    if scheme in ("http", "https"):
        try:
            import httpx

            httpx.get(uri.rstrip("/") + "/health", timeout=2.0)
            return uri
        except Exception:
            print(f"[train] MLflow server {uri} unreachable; using {fallback}")
            return fallback
    if scheme in ("", "file"):
        path = Path(uri[5:] if uri.startswith("file:") else uri)
        if uri.startswith("file://"):
            return uri
        return path.resolve().as_uri()
    return uri


def _enable_file_store(uri: str) -> str:
    # MLflow 3 refuses file stores unless explicitly allowed; the local store is our offline fallback.
    if uri.startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    return uri


def _log_mlflow(cand: Candidate, models_dir: Path, reason: str, meta_path: Path, n_train: int) -> str | None:
    try:
        import mlflow

        mlflow.set_tracking_uri(_enable_file_store(resolve_tracking_uri(models_dir)))
        mlflow.set_experiment("nvda-training")
        with mlflow.start_run(run_name=f"{cand.version}-{reason}") as run:
            mlflow.log_params({**{k: v for k, v in cand.params.items()}, "train_window": policy.TRAIN_WINDOW,
                               "holdout": policy.GATE_HOLDOUT, "n_train": n_train,
                               "n_features": len(FEATURE_COLUMNS), "seed": policy.RANDOM_SEED})
            for prefix, m in (("train", cand.metrics), ("holdout", cand.holdout_metrics)):
                for k, v in m.items():
                    if isinstance(v, (int, float)) and v is not None:
                        mlflow.log_metric(f"{prefix}_{k}", float(v))
            mlflow.set_tags({"data_version": cand.data_version or "unknown", "data_sha256": cand.data_sha256 or "",
                             "trained_through": cand.trained_through, "reason": reason,
                             "model_sha256": cand.model_sha256, "model_version": cand.version})
            mlflow.log_artifact(cand.artifact_path)
            mlflow.log_artifact(str(meta_path))
            run_id = run.info.run_id
        try:  # best effort: model registry entry; step 3 sets the "champion" alias on promotion
            from mlflow.tracking import MlflowClient

            client = MlflowClient()
            try:
                client.get_registered_model(REGISTERED_MODEL_NAME)
            except Exception:
                client.create_registered_model(REGISTERED_MODEL_NAME)
            # plain joblib artifact (not an MLflow "logged model"), so register the run artifact directly
            source = f"{run.info.artifact_uri}/model.joblib"
            mv = client.create_model_version(REGISTERED_MODEL_NAME, source=source, run_id=run_id,
                                             tags={"model_version": cand.version, "model_sha256": cand.model_sha256})
            print(f"[train] registered {REGISTERED_MODEL_NAME} v{mv.version}")
        except Exception as exc:
            print(f"[train] MLflow model registration skipped: {exc}")
        return run_id
    except Exception as exc:  # MLflow must never break training
        print(f"[train] MLflow logging failed (continuing): {exc}")
        return None


def train_candidate(history: pd.DataFrame, models_dir: Path, reason: str, data_version: str | None,
                    params: dict | None = None) -> Candidate:
    models_dir = Path(models_dir)
    valid = validate_bars(frame_to_bars(history), None).valid
    X, y, dates, _ = training_frame(valid)
    X, y = X.iloc[-policy.TRAIN_WINDOW:], y.iloc[-policy.TRAIN_WINDOW:]
    if len(X) < policy.MIN_TRAIN_ROWS:
        raise InsufficientDataError(f"{len(X)} labeled rows < MIN_TRAIN_ROWS={policy.MIN_TRAIN_ROWS}")
    # trained_through = next-session close date of the last labeled row used
    all_dates = list(valid["date"].astype(str))
    last_lab = str(X.index[-1])
    trained_through = all_dates[all_dates.index(last_lab) + 1]
    used = valid[valid["date"].astype(str) <= trained_through]
    data_sha = canonical_sha256(frame_to_bars(used))
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    yv = y.to_numpy()

    # holdout: fit on rows before the last GATE_HOLDOUT, score model and baseline
    h = policy.GATE_HOLDOUT
    est_h = make_model(p).fit(X.iloc[:-h], yv[:-h])
    raw_h = est_h.predict_proba(X.iloc[-h:])[:, 1]
    p_h = np.clip(raw_h, *policy.PROB_CLIP)
    hold = _scores(yv[-h:], p_h)
    hold["coverage"] = float(np.isfinite(raw_h).mean())
    hold["baseline_brier"] = float(np.mean((_causal_baseline(yv, len(yv) - h) - yv[-h:]) ** 2))
    hold["brier_skill_vs_baseline"] = 1 - hold["brier"] / hold["baseline_brier"] if hold["baseline_brier"] else None
    hold["start"], hold["end"] = str(X.index[-h]), str(X.index[-1])

    # final artifact refit on the whole window
    est = make_model(p).fit(X, yv)
    train_m = _scores(yv, np.clip(est.predict_proba(X)[:, 1], *policy.PROB_CLIP))
    train_m["n_train"] = int(len(X))
    train_m["base_rate"] = float(yv.mean())
    bl = BaselineModel().fit(None, yv)
    train_m["baseline_p_up"] = float(bl.p_up_)

    models_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".train-", dir=models_dir))
    art = tmp / "model.joblib"
    joblib.dump({"model": est, "feature_columns": list(FEATURE_COLUMNS), "params": p,
                 "trained_through": trained_through, "data_sha256": data_sha}, art)
    sha = _sha256_file(art)
    version = f"nvda-{trained_through.replace('-', '')}-{sha[:8]}"
    final = models_dir / version
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    cand = Candidate(version=version, artifact_path=str(final / "model.joblib"), model_sha256=sha,
                     trained_through=trained_through, data_sha256=data_sha, data_version=data_version,
                     metrics=train_m, holdout_metrics=hold, mlflow_run_id=None, params=p)
    meta_path = final / "meta.json"
    meta = {**asdict(cand), "reason": reason, "created_at": utc_now_iso(),
            "train_range": [str(X.index[0]), last_lab], "feature_columns": list(FEATURE_COLUMNS)}
    meta_path.write_text(json.dumps(meta, indent=2))
    cand.mlflow_run_id = _log_mlflow(cand, models_dir, reason, meta_path, len(X))
    meta["mlflow_run_id"] = cand.mlflow_run_id
    meta_path.write_text(json.dumps(meta, indent=2))
    return cand


def dvc_md5(dvc_file: Path) -> str | None:
    if not dvc_file.exists():
        return None
    for line in dvc_file.read_text().splitlines():
        line = line.strip().lstrip("- ")
        if line.startswith("md5:"):
            return line.split(":", 1)[1].strip()
    return None


def export_artifacts(cand: Candidate, export_dir: Path) -> Path:
    """Copy model.joblib + meta.json into a git-tracked directory; returns the exported model path."""
    src = Path(cand.artifact_path).parent
    dest = Path(export_dir) / cand.version
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("model.joblib", "meta.json"):
        shutil.copy2(src / name, dest / name)
    if _sha256_file(dest / "model.joblib") != cand.model_sha256:
        raise RuntimeError("exported artifact hash mismatch")
    return dest / "model.joblib"


def write_manifest(cand: Candidate, path: Path, dataset: str, dvc_file: Path, reason: str,
                   exported_path: Path | None = None) -> None:
    manifest = {
        "model_path": str(exported_path or cand.artifact_path),
        "runtime_model_path": cand.artifact_path,
        "model_version": cand.version,
        "model_sha256": cand.model_sha256,
        "trained_through": cand.trained_through,
        "data_sha256": cand.data_sha256,
        "data_version": cand.data_version,
        "dataset": dataset,
        "dvc_file": str(dvc_file),
        "dvc_md5": dvc_md5(dvc_file),
        "mlflow_run_id": cand.mlflow_run_id,
        "mlflow_experiment": "nvda-training",
        "params": cand.params,
        "validation_metrics": cand.holdout_metrics,
        "train_metrics": cand.metrics,
        "reason": reason,
        "generated_at": utc_now_iso(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train a candidate NVDA direction model")
    ap.add_argument("--dataset", default=os.environ.get("DATASET_PATH", "data/nvda.csv"))
    ap.add_argument("--models-dir", default=os.environ.get("MODELS_DIR", "runtime/models"))
    ap.add_argument("--reason", default="manual")
    ap.add_argument("--through", default=None, help="only use bars dated <= YYYY-MM-DD")
    ap.add_argument("--data-version", default=None, help="data version tag (default: DVC md5 of dataset)")
    ap.add_argument("--dvc-file", default=None, help="DVC pointer for the manifest (default: <dataset>.dvc)")
    ap.add_argument("--manifest", default="evidence/model_manifest.json")
    ap.add_argument("--export-dir", default="evidence/models",
                    help="copy model.joblib+meta.json here (git-tracked); '' to disable")
    ap.add_argument("--promote", action="store_true")
    a = ap.parse_args(argv)

    df = load_dataset(a.dataset)
    if a.through:
        df = df[df["date"] <= a.through]
    dvc_file = Path(a.dvc_file or (str(a.dataset) + ".dvc"))  # also accepts data/versions/*.dvcref
    data_version = a.data_version or (f"dvc-md5:{dvc_md5(dvc_file)}" if dvc_md5(dvc_file) else None)
    try:
        cand = train_candidate(df, Path(a.models_dir), a.reason, data_version)
    except InsufficientDataError as exc:
        print(f"[train] BLOCKED: {exc}")
        return 2
    exported = export_artifacts(cand, Path(a.export_dir)) if a.export_dir else None
    write_manifest(cand, Path(a.manifest), a.dataset, dvc_file, a.reason, exported)
    print(json.dumps({k: v for k, v in asdict(cand).items() if k != "metrics"}, indent=2))
    if a.promote:
        try:
            from nvda.registry import ModelRegistry
        except ImportError:
            print("[train] nvda.registry not available; skipping promotion")
        else:
            serving = ModelRegistry(Path(a.models_dir)).promote(cand)
            print(f"[train] promoted {getattr(serving, 'version', cand.version)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
