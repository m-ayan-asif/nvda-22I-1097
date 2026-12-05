"""Versioned local model registry with an atomic champion pointer.

Layout::

    models_dir/<version>/model.joblib + meta.json
    models_dir/baseline-fallback/model.joblib + meta.json
    models_dir/current.json   {champion, previous, promoted_at, history:[...]}

``load_serving`` walks champion -> previous -> baseline-fallback; every load
verifies the on-disk SHA-256 against meta.json so a corrupted/tampered artifact
is never served.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np

from nvda import policy
from nvda.timeutil import utc_now_iso

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

    from nvda.train import Candidate

log = logging.getLogger(__name__)

POINTER = "current.json"
ARTIFACT = "model.joblib"
META = "meta.json"
BASELINE_DIR = "baseline-fallback"
MLFLOW_MODEL_NAME = "nvda-direction"
MLFLOW_TIMEOUT_S = 10.0


class PromotionError(Exception):
    """Promotion could not be verified; the previous pointer was kept."""


class ModelUnavailable(Exception):
    """No champion, previous or baseline model could be loaded."""


@dataclass
class ServingModel:
    version: str
    model: Any
    sha256: str
    trained_through: str | None
    kind: str  # "champion" | "previous" | "baseline-fallback"
    feature_columns: list[str] | None = None
    artifact_path: Path | None = None
    meta: dict = field(default_factory=dict)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


class _RateBaseline:
    """Self-contained historical UP-rate model, used only if nvda.model is unavailable."""

    def __init__(self, p_up: float = 0.5):
        self.p_up = float(p_up)
        self.classes_ = np.array([0, 1])

    def fit(self, X=None, y=None):
        if y is not None and len(y):
            tail = np.asarray(y, dtype=float)[-policy.BASELINE_WINDOW:]
            self.p_up = float(np.clip(np.nanmean(tail), *policy.BASELINE_CLIP))
        return self

    def predict_proba(self, X):
        n = len(X) if X is not None else 1
        return np.column_stack([np.full(n, 1 - self.p_up), np.full(n, self.p_up)])


def _fit_baseline(history_df: "pd.DataFrame") -> tuple[Any, list[str] | None, str | None]:
    """Fit the baseline on history. Prefers nvda.model.BaselineModel (step 2)."""
    try:
        from nvda.features import FEATURE_COLUMNS, training_frame
        from nvda.model import BaselineModel

        X, y, _dates, trained_through = training_frame(history_df)
        if len(X) == 0:
            raise ValueError("no complete labeled feature rows")
        model = BaselineModel().fit(X, y)
        return model, list(FEATURE_COLUMNS), trained_through
    except Exception as exc:  # module not ready or too little data
        log.warning("baseline via nvda.model unavailable (%s); using close-series rate", exc)
    df = history_df.sort_values("date")
    close = df["close"].astype(float).to_numpy()
    if len(close) < 2:
        raise ModelUnavailable("history too short for baseline-fallback")
    labels = (close[1:] > close[:-1]).astype(int)
    return _RateBaseline().fit(None, labels), None, str(df["date"].iloc[-1])[:10]


class ModelRegistry:
    def __init__(self, models_dir: Path | str, mlflow_tracking_uri: str | None = None):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.last_load_errors: list[dict] = []
        self._lock = threading.RLock()

    # ---- pointer -------------------------------------------------------------
    @property
    def pointer_path(self) -> Path:
        return self.models_dir / POINTER

    def current(self) -> dict | None:
        try:
            return json.loads(self.pointer_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            log.error("model pointer unreadable: %s", exc)
            return None

    def history(self) -> list[dict]:
        cur = self.current()
        return list(cur.get("history", [])) if cur else []

    def _write_pointer(self, champion: str, previous: str | None, entry: dict) -> None:
        cur = self.current() or {}
        hist = list(cur.get("history", []))
        hist.append(entry)
        atomic_write_json(
            self.pointer_path,
            {"champion": champion, "previous": previous, "promoted_at": entry["at"], "history": hist[-200:]},
        )

    # ---- loading -------------------------------------------------------------
    def _read_meta(self, version: str) -> dict:
        p = self.models_dir / version / META
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    def load_version(self, version: str, kind: str) -> ServingModel:
        """Load and verify one version; raises on missing/corrupt/sha mismatch."""
        vdir = self.models_dir / version
        path = vdir / ARTIFACT
        if not path.is_file():
            raise FileNotFoundError(f"artifact missing: {path}")
        meta = self._read_meta(version)
        expected = meta.get("model_sha256") or meta.get("sha256")
        actual = file_sha256(path)
        if not expected:
            raise ValueError(f"meta.json for {version} has no model_sha256")
        if actual != expected:
            raise ValueError(f"sha256 mismatch for {version}: file {actual[:12]} != meta {expected[:12]}")
        art = joblib.load(path)
        if isinstance(art, dict):
            model = art.get("model")
            cols = art.get("feature_columns")
            tt = art.get("trained_through") or meta.get("trained_through")
        else:
            model, cols, tt = art, meta.get("feature_columns"), meta.get("trained_through")
        if model is None or not hasattr(model, "predict_proba"):
            raise ValueError(f"artifact {version} has no usable model")
        return ServingModel(
            version=meta.get("version", version), model=model, sha256=actual, trained_through=tt,
            kind=kind, feature_columns=list(cols) if cols is not None else None,
            artifact_path=path, meta=meta,
        )

    def build_baseline_fallback(self, history_df: "pd.DataFrame") -> ServingModel:
        model, cols, tt = _fit_baseline(history_df)
        vdir = self.models_dir / BASELINE_DIR
        vdir.mkdir(parents=True, exist_ok=True)
        path = vdir / ARTIFACT
        tmp = vdir / f".{ARTIFACT}.tmp"
        joblib.dump({"model": model, "feature_columns": cols, "params": {"kind": "baseline",
                     "window": policy.BASELINE_WINDOW}, "trained_through": tt, "data_sha256": None}, tmp)
        os.replace(tmp, path)
        sha = file_sha256(path)
        version = f"baseline-fallback-{sha[:12]}"
        meta = {"version": version, "model_sha256": sha, "trained_through": tt, "kind": "baseline-fallback",
                "created_at": utc_now_iso()}
        atomic_write_json(vdir / META, meta)
        return ServingModel(version=version, model=model, sha256=sha, trained_through=tt,
                            kind="baseline-fallback", feature_columns=cols, artifact_path=path, meta=meta)

    def load_serving(self, history_df: "pd.DataFrame | None" = None) -> ServingModel:
        """champion -> previous -> baseline-fallback. Errors are kept in last_load_errors."""
        with self._lock:
            self.last_load_errors = []
            cur = self.current() or {}
            for kind in ("champion", "previous"):
                version = cur.get(kind)
                if not version:
                    continue
                try:
                    return self.load_version(version, kind)
                except Exception as exc:
                    log.error("cannot load %s %s: %s", kind, version, exc)
                    self.last_load_errors.append({"kind": kind, "version": version, "error": str(exc)})
            if history_df is None:
                raise ModelUnavailable("no loadable champion/previous and no history for baseline-fallback")
            return self.build_baseline_fallback(history_df)

    # ---- promotion -----------------------------------------------------------
    def _ensure_artifact(self, candidate: "Candidate") -> Path:
        vdir = self.models_dir / candidate.version
        dest = vdir / ARTIFACT
        src = Path(candidate.artifact_path)
        vdir.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dest.resolve():
            tmp = vdir / f".{ARTIFACT}.tmp"
            shutil.copyfile(src, tmp)
            os.replace(tmp, dest)
            src_meta = src.parent / META
            if src_meta.is_file() and not (vdir / META).is_file():
                shutil.copyfile(src_meta, vdir / META)
        meta = self._read_meta(candidate.version)
        if not (meta.get("model_sha256") or meta.get("sha256")):
            meta.update({"version": candidate.version, "model_sha256": candidate.model_sha256,
                         "trained_through": candidate.trained_through, "data_sha256": candidate.data_sha256,
                         "data_version": candidate.data_version, "mlflow_run_id": candidate.mlflow_run_id})
            atomic_write_json(vdir / META, meta)
        return dest

    def promote(self, candidate: "Candidate", reason: str = "quality gate passed") -> ServingModel:
        with self._lock:
            dest = self._ensure_artifact(candidate)
            actual = file_sha256(dest)
            if actual != candidate.model_sha256:
                raise PromotionError(f"artifact sha {actual[:12]} != candidate sha {candidate.model_sha256[:12]}")
            old = self.current()
            old_champion = (old or {}).get("champion")
            previous = old_champion if old_champion != candidate.version else (old or {}).get("previous")
            now = utc_now_iso()
            entry = {"action": "promote", "at": now, "promoted_at": now, "version": candidate.version,
                     "champion": candidate.version, "previous": previous, "sha256": actual,
                     "reason": reason, "mlflow_run_id": candidate.mlflow_run_id}
            self._write_pointer(candidate.version, previous, entry)
            try:
                serving = self.load_version(candidate.version, "champion")
                if serving.sha256 != candidate.model_sha256:
                    raise PromotionError("loaded sha differs from candidate sha")
            except Exception as exc:
                if old is not None:
                    atomic_write_json(self.pointer_path, old)
                else:
                    self.pointer_path.unlink(missing_ok=True)
                raise PromotionError(f"post-promotion verification failed: {exc}") from exc
        try:
            ml = self._mlflow_mark_champion(candidate.mlflow_run_id, candidate.version)
        except Exception as exc:  # pragma: no cover - defensive, must never raise
            ml = {"status": "failed", "error": str(exc)[:300]}
        serving.meta = {**serving.meta, "mlflow_promotion": ml}
        with self._lock:
            try:
                cur = self.current()
                if cur and cur.get("history") and cur["history"][-1].get("at") == entry["at"]:
                    cur["history"][-1]["mlflow"] = ml
                    atomic_write_json(self.pointer_path, cur)
            except Exception as exc:
                log.warning("could not record mlflow status in history: %s", exc)
        return serving

    def rollback(self, reason: str = "rollback") -> ServingModel:
        with self._lock:
            cur = self.current() or {}
            prev = cur.get("previous")
            if not prev:
                raise PromotionError("no previous model to roll back to")
            serving = self.load_version(prev, "champion")  # verify before swapping
            now = utc_now_iso()
            entry = {"action": "rollback", "at": now, "promoted_at": now, "version": prev,
                     "mlflow_run_id": serving.meta.get("mlflow_run_id"), "champion": prev,
                     "previous": cur.get("champion"), "sha256": serving.sha256, "reason": reason}
            self._write_pointer(prev, cur.get("champion"), entry)
            return serving

    # ---- MLflow (synchronous, bounded wait, best effort: never raises) ------
    def _mlflow_mark_champion(self, run_id: str | None, version: str | None = None,
                              timeout: float = MLFLOW_TIMEOUT_S) -> dict:
        """Tag the run champion and set registered-model alias ``champion``.

        Runs in a worker thread joined with ``timeout`` so an unreachable server
        cannot stall the agent. Returns a status dict recorded in the history.
        """
        if not run_id:
            return {"status": "skipped", "reason": "no mlflow_run_id"}
        uri = self.mlflow_tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
        result: dict = {"status": "timeout", "run_id": run_id, "model_name": MLFLOW_MODEL_NAME}

        def _work() -> None:
            try:
                os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
                os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
                from mlflow.tracking import MlflowClient

                client = MlflowClient(tracking_uri=uri) if uri else MlflowClient()
                client.set_tag(run_id, "champion", "true")
                client.set_tag(run_id, "promoted_at", utc_now_iso())
                if version:
                    client.set_tag(run_id, "serving_version", version)
                result.update(status="tagged")
                try:
                    mvs = client.search_model_versions(f"name='{MLFLOW_MODEL_NAME}' and run_id='{run_id}'")
                    if mvs:
                        mv = max(mvs, key=lambda m: int(m.version))
                        client.set_registered_model_alias(MLFLOW_MODEL_NAME, "champion", mv.version)
                        result.update(status="aliased", registered_version=str(mv.version))
                    else:
                        result["alias_error"] = "no registered model version for run"
                except Exception as exc:
                    result["alias_error"] = str(exc)[:300]
            except Exception as exc:
                result.update(status="failed", error=str(exc)[:300])

        t = threading.Thread(target=_work, name="mlflow-champion", daemon=True)
        t.start()
        t.join(timeout)
        if result["status"] in ("failed", "timeout"):
            log.warning("mlflow champion marking %s (ignored): %s", result["status"], result.get("error"))
        return dict(result)
