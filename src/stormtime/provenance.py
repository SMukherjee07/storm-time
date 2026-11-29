"""Run provenance + test-lock integrity. Stamp every results file; verify locked rows never change."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype="float64")).tobytes()).hexdigest()


def git_sha(root) -> str:
    try:
        sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True,
                                        stderr=subprocess.DEVNULL).strip() != ""
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def stamp(root, data_files=(), seed=None, extra=None) -> dict:
    import numpy, pandas, scipy
    d = dict(
        utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        git=git_sha(root),
        python=sys.version.split()[0],
        platform=platform.platform(),
        numpy=numpy.__version__, pandas=pandas.__version__, scipy=scipy.__version__,
        seed=seed,
        data={Path(p).name: sha256_file(p) for p in data_files},
    )
    if extra:
        d.update(extra)
    return d


def lock_or_verify(path, payload: dict):
    """First call writes the lock; later calls raise if the locked content changed."""
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("hashes") != payload.get("hashes"):
            raise RuntimeError(f"TEST LOCK VIOLATED: locked rows differ from {path}. "
                               "Data changed or protocol breached; log a deviation before proceeding.")
        return "verified"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return "written"
