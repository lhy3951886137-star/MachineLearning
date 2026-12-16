"""Verify MuJoCo physics, robosuite controls, and headless EGL camera rendering."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=None, help="EGL device index")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    if args.gpu is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(args.gpu)

    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image
    from OpenGL import GL

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "hostname": platform.node(),
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in ("mujoco", "robosuite", "numpy")},
        "MUJOCO_GL": os.environ["MUJOCO_GL"],
        "MUJOCO_EGL_DEVICE_ID": os.environ.get("MUJOCO_EGL_DEVICE_ID", "auto"),
        "DISPLAY": os.environ.get("DISPLAY"),
        "checks": {},
    }
    print(json.dumps(report, indent=2), flush=True)

    model = mujoco.MjModel.from_xml_string('''
    <mujoco>
      <option timestep="0.002"/>
      <worldbody>
        <light pos="2 2 3"/>
        <geom type="plane" size="2 2 .1" rgba=".3 .4 .5 1"/>
        <body pos="0 0 .7"><freejoint/><geom type="sphere" size=".1" mass="1" rgba=".9 .2 .1 1"/></body>
      </worldbody>
    </mujoco>
    ''')
    data = mujoco.MjData(model)
    for _ in range(1000):
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all() and 0.08 < data.qpos[2] < 0.12, data.qpos
    report["checks"]["mujoco_physics"] = {"steps": 1000, "sphere_height": float(data.qpos[2]), "passed": True}
    with mujoco.Renderer(model, height=256, width=256) as renderer:
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0, 0, 0.15]
        camera.distance = 2
        camera.azimuth = 135
        camera.elevation = -25
        renderer.update_scene(data, camera=camera)
        rgb = renderer.render()
        assert rgb.shape == (256, 256, 3) and rgb.std() > 1
        Image.fromarray(rgb).save(args.output_dir / "mujoco.png")
        report["opengl"] = {
            "vendor": GL.glGetString(GL.GL_VENDOR).decode(),
            "renderer": GL.glGetString(GL.GL_RENDERER).decode(),
            "version": GL.glGetString(GL.GL_VERSION).decode(),
        }
    report["checks"]["mujoco_render"] = {"shape": list(rgb.shape), "passed": True}
    print("PASS: MuJoCo physics and EGL rendering", report["opengl"], flush=True)

    import robosuite as suite

    for task in ("Lift", "Stack"):
        env = suite.make(
            env_name=task, robots="Panda", has_renderer=False,
            has_offscreen_renderer=False, use_camera_obs=False,
            control_freq=20, horizon=60, reward_shaping=True,
        )
        try:
            env.reset()
            low, high = env.action_spec
            rng = np.random.default_rng(42)
            started = time.perf_counter()
            for _ in range(50):
                action = np.clip(rng.normal(0, 0.05, size=low.shape), low, high)
                obs, reward, done, info = env.step(action)
                assert np.isfinite(env.sim.data.qpos).all()
                assert np.isfinite(reward)
                assert np.isfinite(obs["robot0_proprio-state"]).all()
            report["checks"]["robosuite_" + task.lower()] = {
                "steps": 50, "action_dim": int(low.size),
                "elapsed_seconds": round(time.perf_counter() - started, 3), "passed": True,
            }
            print("PASS: Panda " + task + " controls and state observations", flush=True)
        finally:
            env.close()

    env = suite.make(
        env_name="Lift", robots="Panda", has_renderer=False,
        has_offscreen_renderer=True, use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=[256, 128], camera_widths=[256, 128], camera_depths=True,
        render_gpu_device_id=args.gpu if args.gpu is not None else -1,
        control_freq=20, horizon=args.steps + 1, reward_shaping=True,
    )
    try:
        obs = env.reset()
        camera_stats = {}
        for camera, size in (("agentview", 256), ("robot0_eye_in_hand", 128)):
            frame = obs[camera + "_image"]
            depth = obs[camera + "_depth"]
            assert frame.shape == (size, size, 3) and frame.dtype == np.uint8
            assert frame.std() > 1 and np.isfinite(depth).all()
            Image.fromarray(frame[::-1]).save(args.output_dir / (camera + ".png"))
            camera_stats[camera] = {"rgb_shape": list(frame.shape), "depth_shape": list(depth.shape), "rgb_std": float(frame.std())}
        low, high = env.action_spec
        rng = np.random.default_rng(42)
        started = time.perf_counter()
        with imageio.get_writer(str(args.output_dir / "panda_lift.mp4"), fps=20, codec="libx264", quality=7) as writer:
            writer.append_data(obs["agentview_image"][::-1])
            for _ in range(args.steps):
                action = np.clip(rng.normal(0, 0.08, size=low.shape), low, high)
                obs, reward, done, info = env.step(action)
                assert np.isfinite(env.sim.data.qpos).all() and np.isfinite(reward)
                writer.append_data(obs["agentview_image"][::-1])
        report["checks"]["robosuite_rgb_depth_video"] = {
            "steps": args.steps, "cameras": camera_stats,
            "elapsed_seconds": round(time.perf_counter() - started, 3), "passed": True,
        }
        print("PASS: Panda Lift RGB/depth cameras and MP4 recording", flush=True)
    finally:
        env.close()

    report["passed"] = True
    (args.output_dir / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print("ALL CHECKS PASSED. Artifacts: " + str(args.output_dir), flush=True)


if __name__ == "__main__":
    main()
