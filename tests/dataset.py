"""Resolve the development CSV for tests, in the repo checkout and inside the container."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def resolve_dataset() -> str:
    """DATASET_PATH (container: /data/nvda.csv) -> repo data/nvda.csv -> try `dvc pull` once."""
    env = os.environ.get("DATASET_PATH")
    local = REPO / "data" / "nvda.csv"
    for cand in (env, str(local)):
        if cand and Path(cand).is_file():
            return str(cand)
    if shutil.which("dvc") or shutil.which("uv"):
        cmd = ["dvc", "pull", "-r", "azure-public"] if shutil.which("dvc") else ["uv", "run", "dvc", "pull", "-r", "azure-public"]
        try:
            subprocess.run(cmd, cwd=REPO, check=False, capture_output=True, timeout=120)
        except Exception:
            pass
    return str(local)


DATASET = resolve_dataset()
HAVE_DATASET = Path(DATASET).is_file()
