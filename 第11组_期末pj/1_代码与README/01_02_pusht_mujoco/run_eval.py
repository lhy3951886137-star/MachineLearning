"""Unified evaluation entry point for Tasks 1 & 2 (MuJoCo Push-T main checkpoints)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS_ROOT = ROOT.parent.parent / "2_模型权重" / "01_02_pusht_mujoco"


def resolve_weight(rel: str) -> Path:
    local = ROOT / rel
    if local.exists():
        return local
    separated = WEIGHTS_ROOT / rel
    if separated.exists():
        return separated
    raise FileNotFoundError(
        f"Expected main checkpoint missing. Checked:\n  1) {local}\n  2) {separated}"
    )


MODELS = {
    "a06_state_act": {
        "desc": "Task 1 Normal Push-T | Pre-LN State-ACT v2 (50/50 = 100%)",
        "checkpoint": "act_v2/runs/state_act_v2_150/best.pt",
        "cmd": lambda ckpt, out, ep: [
            sys.executable, "-m", "act_v2.confirm_state",
            "--checkpoint", str(ckpt), "--out", str(out),
        ],
    },
    "d02_state_dp": {
        "desc": "Task 1 Normal Push-T | Precision State-Diffusion (46/50 = 92%)",
        "checkpoint": "round4/runs/precision_diffusion_100k/best.pt",
        "cmd": lambda ckpt, out, ep: [sys.executable, str(ROOT / "round4_finish.py")],
    },
    "v07_vision_act": {
        "desc": "Task 1 Normal Push-T | Dual-Camera Vision-ACT Keypoint (45/50 = 90%)",
        "checkpoint": "act_v2/runs/vision_act_v2_kp/best.pt",
        "cmd": lambda ckpt, out, ep: [
            sys.executable, "-m", "act_v2.confirm_vision",
            "--checkpoint", str(ckpt), "--out", str(out),
        ],
    },
    "v06_vision_dp": {
        "desc": "Task 1 Normal Push-T | Dual-Camera Vision-Diffusion (45/50 = 90%)",
        "checkpoint": "stage2/runs/vision_diffusion/best.pt",
        "cmd": lambda ckpt, out, ep: [sys.executable, str(ROOT / "run_vision.py")],
    },
    "v08_random_vision_act": {
        "desc": "Task 2 Full-Random 360° Push-T | Vision-ACT v3 (92/100 = 92%)",
        "checkpoint": "act_v2/runs/full_random_vision_act_v3/best.pt",
        "cmd": lambda ckpt, out, ep: [
            sys.executable, "-m", "act_v2.full_random_vision",
            "--confirm", "--checkpoint", str(ckpt), "--out", str(out), "--horizons", "18",
        ],
    },
    "a07_random_state_act": {
        "desc": "Task 2 Full-Random 360° Push-T | State-ACT v4 (228/250 blind = 91.2%, 276/300 = 92.0%)",
        "checkpoint": "act_v2/runs/full_random_state_act_v4/latest.pt",
        "cmd": lambda ckpt, out, ep: [
            sys.executable, str(ROOT / "act_v2/confirm_aperiodic_300.py"),
        ],
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(MODELS.keys()), required=True,
                        help="Main checkpoint preset to evaluate")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (optional)")
    parser.add_argument("--dry-run", action="store_true", help="Verify checkpoint & print exact command without launching simulation")
    args = parser.parse_args()

    spec = MODELS[args.model]
    ckpt = resolve_weight(spec["checkpoint"])
    out_dir = (args.out or (ROOT / "eval_outputs" / args.model)).resolve()
    cmd = spec["cmd"](ckpt, out_dir, None)

    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
    env["PUSHT_CHECKPOINT"] = str(ckpt)
    print(f"[Model] {spec['desc']}")
    print(f"[Checkpoint] {ckpt} ({ckpt.stat().st_size / 1048576:.1f} MB)")
    print(f"[Command] {' '.join(cmd)}")
    if args.dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


if __name__ == "__main__":
    main()
