"""Export MLflow runs (local file store) to evidence/mlflow_runs.json so run lineage is in git.

Usage: uv run python scripts/export_mlflow_runs.py [--store runtime/mlruns] [--out evidence/mlflow_runs.json]
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
from mlflow.tracking import MlflowClient  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--store", default="runtime/mlruns")
ap.add_argument("--out", default="evidence/mlflow_runs.json")
a = ap.parse_args()
c = MlflowClient(Path(a.store).resolve().as_uri())
out = {"tracking_uri": f"file:./{a.store} (local file store; git-ignored)", "experiments": {}}
for name in ["nvda-training", "nvda-model-selection"]:
    e = c.get_experiment_by_name(name)
    if e is None:
        continue
    runs = c.search_runs([e.experiment_id], order_by=["attributes.start_time ASC"])
    out["experiments"][name] = [
        {"run_id": r.info.run_id, "run_name": r.info.run_name, "status": r.info.status,
         "start_time_ms": r.info.start_time, "params": r.data.params, "metrics": r.data.metrics,
         "tags": {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")},
         "artifacts": [x.path for x in c.list_artifacts(r.info.run_id)]}
        for r in runs
    ]
try:
    out["registered_models"] = {
        "nvda-direction": [
            {"version": v.version, "run_id": v.run_id, "source": v.source, "tags": v.tags,
             "aliases": list(getattr(v, "aliases", []) or [])}
            for v in c.search_model_versions("name='nvda-direction'")
        ]
    }
except Exception as exc:  # registry optional
    out["registered_models"] = {"error": str(exc)}
Path(a.out).write_text(json.dumps(out, indent=2))
print(f"wrote {a.out}")
