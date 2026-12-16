"""Optional helper: materialize weights from 2_模型权重/ into 1_代码与README/ via hardlink, symlink, or copy.

Note: Unified launchers (run_eval.py, run_demo.py, run_eval_demo.sh, and Task 7 evaluate scripts)
already locate weights inside ../2_模型权重/ automatically. Run this script only if you want to invoke
internal submodule scripts directly or launch the unified web workbench (08_unified_web_workbench/).

Usage:
    python 1_代码与README/setup_weights.py --mode hardlink
    python 1_代码与README/setup_weights.py --mode hardlink --include-workbench
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent
PKG_ROOT = CODE_ROOT.parent
MANIFEST = PKG_ROOT / "2_模型权重" / "WEIGHTS_MANIFEST.csv"


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            mode = "copy"
    if mode == "symlink":
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("hardlink", "symlink", "copy"), default="hardlink")
    parser.add_argument("--include-workbench", action="store_true",
                        help="Also link B3, Vision-ACT v3, and 12 DP3+ weights into 08_unified_web_workbench/")
    args = parser.parse_args()

    count = 0
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            src = PKG_ROOT / row["weight_path"]
            dst = PKG_ROOT / row["legacy_code_path"]
            assert src.exists(), f"Missing weight: {src}"
            link_or_copy(src, dst, args.mode)
            count += 1
    print(f"Materialized {count} weights into 1_代码与README/ using mode={args.mode}.")

    if args.include_workbench:
        wb = CODE_ROOT / "08_unified_web_workbench"
        extra = [
            (
                PKG_ROOT / "2_模型权重/04_05_06_robosuite_grasping/models/main_frozen_reference_seed44/policy.pt",
                wb / "models/main_frozen_reference_seed44/policy.pt",
            ),
            (
                PKG_ROOT / "2_模型权重/01_02_pusht_mujoco/act_v2/runs/full_random_vision_act_v3/best.pt",
                wb / "pj7/act-pusht/act_v2/runs/full_random_vision_act_v3/best.pt",
            ),
        ]
        dp3_src = PKG_ROOT / "2_模型权重/03_generalized_pushing/policies"
        for pt in sorted(dp3_src.glob("G-*/best.pt")):
            extra.append((pt, wb / "pj7/generalized/policies" / pt.parent.name / "best.pt"))
        for src, dst in extra:
            assert src.exists(), f"Missing workbench weight: {src}"
            link_or_copy(src, dst, args.mode)
        print(f"Linked {len(extra)} weights into 08_unified_web_workbench/.")


if __name__ == "__main__":
    main()
