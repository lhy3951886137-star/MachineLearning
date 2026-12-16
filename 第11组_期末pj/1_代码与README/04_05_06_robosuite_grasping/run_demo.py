"""Unified demo/evaluation runner for Tasks 4, 5 & 6 (MuJoCo/robosuite Grasping)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS_ROOT = ROOT.parent.parent / "2_模型权重" / "04_05_06_robosuite_grasping"


def resolve_weight(rel: str) -> Path:
    local = ROOT / rel
    if local.exists():
        return local
    separated = WEIGHTS_ROOT / rel
    if separated.exists():
        return separated
    raise FileNotFoundError(
        f"Missing weight. Checked:\n  1) {local}\n  2) {separated}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=("smoke", "task4_lift50", "task4_lift20", "task5_hsv_expert", "task5_mask_act", "task6_b3"),
        default="task6_b3",
        help="Which task/model preset to run",
    )
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (default: 0; -1 for CPU)")
    parser.add_argument("--color", choices=("red", "yellow", "blue"), default="red", help="Target color for Task 6 B3")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes for Task 4/5 evaluation")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved command and verify weights without running")
    args = parser.parse_args()

    env = os.environ.copy()
    if args.gpu >= 0:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        env["MUJOCO_EGL_DEVICE_ID"] = str(args.gpu)
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
    if os.name == "nt":
        env.setdefault("MUJOCO_GL", "glfw")
    else:
        env.setdefault("MUJOCO_GL", "egl")
        env.setdefault("PYOPENGL_PLATFORM", "egl")

    if args.task == "smoke":
        cmd = [sys.executable, str(ROOT / "smoke_test.py"), "--gpu", str(max(args.gpu, 0))]
    elif args.task == "task4_lift50":
        ckpt = resolve_weight("experiments/lift_act_v1/act_50/policy.pt")
        cmd = [sys.executable, "-m", "lift_act.evaluate", "--demos", "50", "--gpu", str(max(args.gpu, 0)),
               "--split", "test", "--episodes", str(args.episodes), "--query-every", "5", "--checkpoint", str(ckpt)]
    elif args.task == "task4_lift20":
        ckpt = resolve_weight("experiments/lift_act_v1/act_20/policy.pt")
        cmd = [sys.executable, "-m", "lift_act.evaluate", "--demos", "20", "--gpu", str(max(args.gpu, 0)),
               "--split", "test", "--episodes", str(args.episodes), "--query-every", "5", "--checkpoint", str(ckpt)]
    elif args.task == "task5_hsv_expert":
        # Analytic HSV+OSC expert requires NO model weights
        cmd = [sys.executable, "-m", "colorlift.verify", "--gpu", str(max(args.gpu, 0))]
    elif args.task == "task5_mask_act":
        ckpt = resolve_weight("experiments/colorlift_v1/mask/policy.pt")
        cmd = [sys.executable, "-m", "colorlift.evaluate", "--variant", "mask",
               "--checkpoint", str(ckpt), "--split", "test", "--episodes", str(args.episodes),
               "--output", str(ROOT / "outputs/task5_mask_eval")]
    else:  # task6_b3
        ckpt = resolve_weight("models/main_frozen_reference_seed44/policy.pt")
        cmd = [sys.executable, str(ROOT / "scripts/run_b3.py"),
               "--gpu", str(args.gpu), "--color", args.color, "--checkpoint", str(ckpt)]

    print("[Task]", args.task)
    print("[Command]", " ".join(cmd))
    if args.dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


if __name__ == "__main__":
    main()
