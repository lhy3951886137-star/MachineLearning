"""Reproduce the unmodified official PushT state teacher before obstacle training."""
import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import importlib.metadata as metadata
import numpy as np
import torch
from common import ROOT, init_torch, prepare_sapien, save, sha, now, gpu_snapshot
from official_ppo import load_official
OUT = 'preflight/original_controller'


def main():
    device = init_torch()
    checkpoint = ROOT / "vendor/official_ppo.pt"
    assert sha(checkpoint) == "310ca96750e285573a424dca270a732bccd74bf44f09f26e0fe81016899aa340"
    runtime = prepare_sapien()
    import gymnasium as gym
    import mani_skill.envs
    import mani_skill
    from legacy_control import enable
    enable()
    native = load_official(checkpoint).to(device).eval()
    extended = load_official(checkpoint, 43).to(device).eval()
    x = torch.randn(16, 43, device=device)
    with torch.no_grad():
        error = float((native.action(x[:, :31]) - extended.action(x)).abs().max())
    assert error <= 1e-6
    save(OUT+'/initialization_audit.json', dict(status="PASS", original_inputs=31, extended_inputs=43, action_dim=3, zero_column_extension_max_error=error, optimizer_updates=0, official_sha256=sha(checkpoint)))
    env = gym.make("PushT-v1", num_envs=20, obs_mode="state", control_mode="pd_ee_delta_pos", sim_backend="physx_cuda:0", render_backend="gpu:0", max_episode_steps=100, enhanced_determinism=True)
    started = time.time()
    results = []
    try:
        u = env.unwrapped
        binding = dict(torch_uuid=str(torch.cuda.get_device_properties(0).uuid), sim_device=str(u._sim_device), render_device=str(u._render_device), device=str(u.device), physical_gpu=2, runtime=runtime)
        assert str(u.device) in ["cuda:0", "cuda"]
        save(OUT+'/device_binding.json', binding)
        for batch in range(5):
            seeds = list(range(2300000+20*batch, 2300020+20*batch))
            obs, info = env.reset(seed=seeds)
            assert obs.shape == (20, 31) and torch.isfinite(obs).all(), obs.shape
            first = obs.detach().cpu().numpy()
            ever = torch.zeros(20, dtype=torch.bool, device=device)
            maximum = torch.zeros(20, device=device)
            frames = []
            for t in range(100):
                with torch.no_grad():
                    action = native.action(obs)
                assert action.shape == (20, 3) and torch.isfinite(action).all()
                obs, reward, terminated, truncated, info = env.step(action)
                coverage = u.pseudo_render_intersection()
                ever |= info["success"]
                maximum = torch.maximum(maximum, coverage)
                if batch == 0 and t % 2 == 0:
                    frames.append(u.render_rgb_array()[0].detach().cpu().numpy())
            for i, seed in enumerate(seeds):
                results.append(dict(seed=seed, success_once=int(ever[i]), success_at_end=int(info["success"][i]), maximum_coverage=float(maximum[i]), final_coverage=float(coverage[i])))
            np.savez_compressed(ROOT / OUT / f"native_initial_batch_{batch}.npz", observations=first)
            if frames:
                import imageio.v2 as imageio
                imageio.mimwrite(ROOT / OUT / 'native_official_seed_2300000.mp4', np.asarray(frames), fps=10, codec="libx264", macro_block_size=1, ffmpeg_log_level="error")
            progress = dict(completed=len(results), total=100, latest=results[-1], updated_beijing=now(), physical_gpu=2)
            save(OUT+'/native_progress.json', progress)
            print(progress, flush=True)
        out = dict(status="PASS" if sum(v["success_at_end"] for v in results) >= 50 else "needs_attention", n=100, success_at_end=np.mean([v["success_at_end"] for v in results]), success_once=np.mean([v["success_once"] for v in results]), mean_maximum_coverage=np.mean([v["maximum_coverage"] for v in results]), mean_final_coverage=np.mean([v["final_coverage"] for v in results]), seconds=time.time()-started, official_checkpoint_sha256=sha(checkpoint), environment="unmodified ManiSkill PushT-v1 / panda_stick / pd_ee_delta_pos", no_obstacles=True, not_the_obstacle_comparison=True, versions={p:metadata.version(p) for p in ["mani-skill", "sapien", "torch", "gymnasium"]}, device=binding, gpu=gpu_snapshot(), results=results, completed_beijing=now())
        out['environment'] = 'ManiSkill PushT-v1 / panda_stick; official demo-commit translation-only delta IK restored; current engine version separately recorded'
        save(OUT+'/native_official_result.json', out)
        print({k:v for k,v in out.items() if k != "results"}, flush=True)
        assert out["status"] == "PASS", "Native official reproduction gate failed; inspect compatibility before obstacle training"
    finally:
        env.close()


if __name__ == "__main__":
    main()
