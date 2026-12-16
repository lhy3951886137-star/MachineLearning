"""Pre-registration throughput/memory admission probe; zero optimizer updates."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '2')
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
import argparse
import time
import torch
import subprocess
from common import ROOT, init_torch, prepare_sapien, save, now, gpu_snapshot


def main():
    n = argparse.ArgumentParser()
    n.add_argument('--envs', type=int, required=True)
    count = n.parse_args().envs
    init_torch()
    prepare_sapien()
    from legacy_control import enable
    enable()
    import gymnasium as gym
    import obstacle_env
    from official_ppo import load_official
    before = gpu_snapshot()
    env = gym.make('PushTThreeCubes-v1', num_envs=count, obs_mode='state', control_mode='pd_ee_delta_pos', sim_backend='physx_cuda:0', render_backend='gpu:0', enhanced_determinism=True,
                   human_render_camera_configs=dict(width=128, height=128), sim_config=dict(gpu_memory_config=dict(found_lost_pairs_capacity=2**22)))
    try:
        obs, _ = env.reset(seed=list(range(2290000, 2290000+count)))
        actor = load_official(ROOT/'vendor/official_ppo.pt', 43).cuda().eval()
        begin = time.time()
        for _ in range(32):
            with torch.no_grad():
                action = actor.action(obs)
            obs, _, _, _, info = env.step(action)
            assert torch.isfinite(obs).all()
        torch.cuda.synchronize()
        seconds = time.time()-begin
        free = int(subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=memory.free','--format=csv,noheader,nounits'], text=True).strip())
        out = dict(status='PASS' if free >= 4096 else 'INSUFFICIENT_RESERVE', environments=count, control_steps=32, seconds=seconds, transitions_per_second=count*32/seconds, remaining_memory_MiB=free, before=before, after=gpu_snapshot(), optimizer_updates=0, checked_beijing=now())
        save(f'preflight/resource_{count}.json', out)
        print(out, flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
