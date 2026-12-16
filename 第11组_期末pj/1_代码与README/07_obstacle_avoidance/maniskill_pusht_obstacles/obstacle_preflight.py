"""Audit matched observations, cube placement, substep contacts and resource use."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '2')
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
import time
import numpy as np
import torch
from common import ROOT, init_torch, prepare_sapien, read, save, now, gpu_snapshot
from official_ppo import load_official


def main():
    init_torch()
    prepare_sapien()
    assert read('preflight/original_controller/native_official_result.json')['status'] == 'PASS'
    from legacy_control import enable
    enable()
    import gymnasium as gym
    import obstacle_env
    from obstacle_env import rectangle_separated
    seeds = list(range(2299000, 2299016))
    kwargs = dict(num_envs=16, obs_mode='state', control_mode='pd_ee_delta_pos', sim_backend='physx_cuda:0', render_backend='gpu:0', enhanced_determinism=True,
                  human_render_camera_configs=dict(width=128, height=128), sim_config=dict(gpu_memory_config=dict(found_lost_pairs_capacity=2**22)))
    native = gym.make('PushT-v1', **kwargs)
    first, _ = native.reset(seed=seeds)
    first = first.clone()
    native.close()
    env = gym.make('PushTThreeCubes-v1', **kwargs)
    u = env.unwrapped
    try:
        obs, _ = env.reset(seed=seeds)
        assert obs.shape == (16, 43) and torch.isfinite(obs).all()
        prefix_error = float((obs[:, :31]-first).abs().max())
        assert prefix_error <= 1e-6, prefix_error
        a = load_official(ROOT/'vendor/official_ppo.pt').cuda().eval()
        b = load_official(ROOT/'vendor/official_ppo.pt', 43).cuda().eval()
        with torch.no_grad():
            action_error = float((a.action(obs[:, :31])-b.action(obs)).abs().max())
        assert action_error <= 1e-6
        zero = torch.zeros(16, 3, device='cuda')
        for _ in range(2):
            obs, _, _, _, info = env.step(zero)
        initial_contacts = int(info['collision'].sum())
        assert initial_contacts == 0, 'Initial cube/robot/T placements have physical contact'
        # Synthetic overlap with T: tests actual PhysX pair-query monitoring, not a fabricated flag.
        env.reset(seed=seeds)
        p = u.tee.pose.p.clone()
        p[:, 2] = 0.02
        from mani_skill.utils.structs import Pose
        u.cubes[0].set_pose(Pose.create_from_pq(p=p))
        u.scene._gpu_apply_all()
        for _ in range(2):
            _, _, _, _, tinfo = env.step(zero)
        tee_hits = int(tinfo['tee_collision'].sum())
        assert tee_hits == 16
        # Synthetic overlap around the physical stick just above its TCP.
        env.reset(seed=seeds)
        p = u.agent.tcp.pose.p.clone()
        p[:, 2] += 0.04
        u.cubes[0].set_pose(Pose.create_from_pq(p=p))
        u.scene._gpu_apply_all()
        for _ in range(2):
            _, _, _, _, rinfo = env.step(zero)
        robot_hits = int(rinfo['robot_collision'].sum())
        assert robot_hits == 16
        env.reset(seed=seeds)
        start = time.time()
        for _ in range(30):
            with torch.no_grad():
                action = b.action(obs)
            obs, _, _, _, info = env.step(action)
            assert torch.isfinite(obs).all()
        seconds = time.time()-start
        frame = u.render_rgb_array()[0].detach().cpu().numpy()
        import imageio.v2 as imageio
        imageio.imwrite(ROOT/'preflight/three_cubes_scene.png', frame)
        out = dict(status='PASS', checked_beijing=now(), optimizer_updates=0, observation_dimension=43, original31D_prefix_error=prefix_error,
                   unchanged_initial_policy_action_error=action_error, initial_physical_contacts=initial_contacts,
                   forced_T_contact_detected=tee_hits, forced_robot_contact_detected=robot_hits, tested_envs=16,
                   contact_scope='All robot links and T against all3 cubes, every physics substep; impulse norm>1e-6N*s',
                   seconds_per_vector_control_step=seconds/30, gpu=gpu_snapshot(), cube_edge_m=0.04,
                   task='Official Panda-stick PushT with3 static cubes; not prior xArm7 reaching', seeds=seeds)
        save('artifacts/obstacle_interface_audit.json', out)
        print(out, flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
