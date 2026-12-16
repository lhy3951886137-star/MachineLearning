"""Shared registered environment configuration for all matched comparisons."""
def make_env(count):
    import gymnasium as gym
    import obstacle_env
    return gym.make('PushTThreeCubes-v1', num_envs=count, obs_mode='state', reward_mode='dense',
                    control_mode='pd_ee_delta_pos', sim_backend='physx_cuda:0', render_backend='gpu:0',
                    enhanced_determinism=True, human_render_camera_configs=dict(width=128, height=128),
                    sim_config=dict(gpu_memory_config=dict(found_lost_pairs_capacity=2**22)))
