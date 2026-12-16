"""One-click runner for all 243 unit tests in Task 3 (DP3+ TAMP unified_v36)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    env = os.environ.copy()
    extra = [str(ROOT / "source"), str(ROOT / "teacher-frozen")]
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(extra + ([prev] if prev else []))
    cmd = [
        sys.executable, "-m", "unittest", "discover",
        "-s", str(ROOT / "source" / "pointworld_dp3"),
        "-p", "test_*.py",
    ] + sys.argv[1:]
    print("[Running Task 3 Unit Tests]", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT), env=env))


if __name__ == "__main__":
    main()
