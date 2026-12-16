"""One-click offline self-check for 第11组_期末pj submission package.

Verifies:
  1. Required 5-directory structure, 5 properly named member reports, and Pre PPT exist.
  2. All 36 main checkpoints in 2_模型权重/WEIGHTS_MANIFEST.csv exist and match exact bytes & SHA-256.
  3. All Python source files across 1_代码与README/ compile cleanly with zero syntax errors.
  4. Zero hardcoded personal paths (/essfs100/, C:/Users/LHY) or server GPU UUID locks remain in runnable code.
  5. 4_实验结果与可视化/ total size is strictly <= 500.00 MB.
  6. Dry-run resolution of unified launchers (Tasks 1/2 & Tasks 4/5/6) locating weights inside 2_模型权重/.
  7. All 243 unit tests in Task 3 (03_generalized_pushing) pass out of the box.
"""
from __future__ import annotations

import csv
import hashlib
import py_compile
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIR_CODE = ROOT / "1_代码与README"
DIR_WEIGHTS = ROOT / "2_模型权重"
DIR_REPORTS = ROOT / "3_每位成员的报告"
DIR_VIZ = ROOT / "4_实验结果与可视化"
DIR_PRE = ROOT / "5_Pre材料"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_structure() -> None:
    print("\n[1/7] Checking 5-directory structure, member reports, and Pre slides...")
    for d in (DIR_CODE, DIR_WEIGHTS, DIR_REPORTS, DIR_VIZ, DIR_PRE):
        assert d.is_dir(), f"Missing required directory: {d.name}"
    expected_reports = [
        "龚健超_24300720110_期末报告.pdf",
        "刘浩宇_25303090082_期末报告.pdf",
        "李宜聪_24300720171_期末报告.pdf",
        "杨程棋_24300720190_期末报告.pdf",
        "孔令祺_24300720196_期末报告.pdf",
    ]
    for r in expected_reports:
        p = DIR_REPORTS / r
        assert p.is_file() and p.stat().st_size > 10000, f"Missing or invalid report: {r}"
    pre_files = [p for p in DIR_PRE.iterdir() if p.is_file() and p.suffix.lower() in {".pptx", ".ppt", ".pdf"}]
    assert pre_files, "No PPT/PDF found in 5_Pre材料/"
    print(f"  PASS: 5 directories, {len(expected_reports)}/5 reports, and {len(pre_files)} Pre file(s) verified.")


def check_weights() -> None:
    print("\n[2/7] Checking 2_模型权重/WEIGHTS_MANIFEST.csv (existence, bytes, SHA-256)...")
    manifest = DIR_WEIGHTS / "WEIGHTS_MANIFEST.csv"
    assert manifest.exists(), "2_模型权重/WEIGHTS_MANIFEST.csv missing!"
    count = 0
    total_bytes = 0
    with manifest.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            p = ROOT / row["weight_path"]
            assert p.exists(), f"Missing weight: {row['weight_path']}"
            sz = p.stat().st_size
            assert sz == int(row["bytes"]), f"Size mismatch for {row['weight_path']}: {sz} != {row['bytes']}"
            digest = sha256_file(p)
            assert digest == row["sha256"], f"SHA-256 mismatch for {row['weight_path']}"
            count += 1
            total_bytes += sz
    print(f"  PASS: {count}/{count} weights verified ({total_bytes / 1073741824:.2f} GB).")


def check_syntax() -> None:
    print("\n[3/7] Compiling all Python source files in 1_代码与README/...")
    py_files = sorted(DIR_CODE.rglob("*.py"))
    failures = []
    for p in py_files:
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as exc:
            failures.append((p.relative_to(ROOT).as_posix(), str(exc)))
    assert not failures, f"Syntax errors found: {failures[:5]}"
    print(f"  PASS: {len(py_files)}/{len(py_files)} Python files compiled cleanly.")


def check_portability() -> None:
    print("\n[4/7] Checking runnable code for hardcoded personal paths or server GPU locks...")
    bad_pat = re.compile(r'(/essfs100/|C:\\Users\\LHY|C:/Users/LHY|Only physical GPU2 is authorized)')
    offenders = []
    for p in sorted(DIR_CODE.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if bad_pat.search(txt):
            offenders.append(rel)
    assert not offenders, f"Portability blockers remain in: {offenders}"
    print("  PASS: Zero personal paths or server GPU lockouts found.")


def check_viz_size() -> None:
    print("\n[5/7] Checking 4_实验结果与可视化/ total size (must be <= 500 MB)...")
    files = [p for p in DIR_VIZ.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in files)
    mb = total_bytes / 1048576
    assert total_bytes <= 500 * 1048576, f"Visualization directory exceeds 500 MB: {mb:.2f} MB"
    print(f"  PASS: {len(files)} files, total = {mb:.2f} MB (<= 500.00 MB limit).")


def check_launchers() -> None:
    print("\n[6/7] Dry-run testing unified launchers resolving weights from 2_模型权重/...")
    for model in ["a06_state_act", "d02_state_dp", "v07_vision_act", "v06_vision_dp", "v08_random_vision_act", "a07_random_state_act"]:
        subprocess.run(
            [sys.executable, str(DIR_CODE / "01_02_pusht_mujoco/run_eval.py"), "--model", model, "--dry-run"],
            check=True, stdout=subprocess.DEVNULL,
        )
    for task in ["smoke", "task4_lift50", "task4_lift20", "task5_hsv_expert", "task5_mask_act", "task6_b3"]:
        subprocess.run(
            [sys.executable, str(DIR_CODE / "04_05_06_robosuite_grasping/run_demo.py"), "--task", task, "--dry-run"],
            check=True, stdout=subprocess.DEVNULL,
        )
    print("  PASS: All 12 launcher presets resolved weights from 2_模型权重/ cleanly.")


def check_task3_tests() -> None:
    print("\n[7/7] Running Task 3 unit test suite (243 tests)...")
    res = subprocess.run([sys.executable, str(DIR_CODE / "03_generalized_pushing/run_tests.py")], check=False)
    assert res.returncode == 0, f"Task 3 unit tests failed with exit code {res.returncode}"
    print("  PASS: All Task 3 unit tests succeeded.")


def main() -> None:
    print(f"=== Verifying Submission Package at: {ROOT} ===")
    check_structure()
    check_weights()
    check_syntax()
    check_portability()
    check_viz_size()
    check_launchers()
    check_task3_tests()
    print("\nALL 7 CHECKS PASSED! 第11组_期末pj submission package is ready.")


if __name__ == "__main__":
    main()
