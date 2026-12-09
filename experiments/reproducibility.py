"""Reproducibility metadata: code version, git commit, library versions, host."""
from __future__ import annotations

import datetime as _dt
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (out.stdout.strip() or "no-commit") + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def environment() -> dict:
    import numpy, scipy
    from config import CODE_VERSION
    env = dict(code_version=CODE_VERSION, git=git_commit(), python=platform.python_version(),
               numpy=numpy.__version__, scipy=scipy.__version__, platform=platform.platform(),
               timestamp=_dt.datetime.now().isoformat(timespec="seconds"))
    try:
        import qutip
        env["qutip"] = qutip.__version__
    except Exception:
        env["qutip"] = "not installed"
    return env
