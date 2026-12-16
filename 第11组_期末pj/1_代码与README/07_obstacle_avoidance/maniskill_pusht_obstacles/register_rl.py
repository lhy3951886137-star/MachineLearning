"""Freeze the first learning stage only after native and contact audits pass."""
from pathlib import Path
from common import ROOT, read, save, sha, now


def main():
    assert read('preflight/original_controller/native_official_result.json')['status'] == 'PASS'
    assert read('artifacts/obstacle_interface_audit.json')['status'] == 'PASS'
    assert read('artifacts/act_interface_audit.json')['status'] == 'PASS'
    assert read('preflight/resource_1024.json')['status'] == 'PASS'
    assert not (ROOT/'artifacts/rl_registration.json').exists()
    protocol = dict(version=1, registered_beijing=now(), seed=42, physical_gpu=2, maximum_simultaneous_training=1,
        official_checkpoint='vendor/official_ppo.pt', official_checkpoint_sha256=sha(ROOT/'vendor/official_ppo.pt'),
        official_dataset_revision='d674485bbffdd533914e52d272fdda34c0515608', official_controller_commit='baab60ede2e89167c1b7aaed41a9aa8e690a9d1e',
        environment='PushTThreeCubes-v1 / ManiSkill3.0.1 / SAPIEN3.0.3 / official original translation-only delta IK',
        state='Original31D state, append3*(xyz,yaw)=43; fixed4cm cube size known to every policy', action='3 normalized EE translation increments, official pd_ee_delta_pos scaling',
        cubes=3, cube_edge_m=0.04, contact_impulse_threshold_Ns=1e-6, collision_scope='Any robot-link or T contact with any cube, every physics substep',
        maximum_episode_control_steps=150, strict_success='Official T coverage>=.90 before horizon with no earlier obstacle contact',
        num_envs=1024, rollout_steps=32, environment_steps=20971520, learning_rate=1e-4,
        update_epochs=4, minibatches=32, gamma=0.99, gae_lambda=0.95, clip=0.2,
        value_coefficient=0.5, entropy_coefficient=0.01, max_grad_norm=0.5, target_kl=0.1,
        optimizer='Adam eps1e-5; new optimizer; source actor+critic strictly loaded; zero new input columns',
        schedule='Linear learning rate1e-4 to1e-5; all3 cubes present; first25% gradually changes far placements to full fixed distribution; remaining75% full distribution',
        training_reset_call_seed_start=310000000, development_seeds=list(range(2320000,2320040)),
        evaluation_interval_iterations=64, selection='Lexicographic strict development success then mean maximum coverage; step0 included; keep earliest exact tie',
        teacher_gate_minimum_development_success=0.5,
        later_stages='Teacher qualification, equal-budget official-state-ACT random vs nonofficial compatible transfer, actual ACT-failure continuous corrections, equal-budget correction fine-tuning, sealed paired final100 layouts',
        final_test_seed_range=[2390000,2390099], final_test_sealed=True,
        previous_xarm7_reaching_result='Background only: different robot/task/observations/actions; not a direct official-vs-nonofficial success comparison',
        no_obstacle_baseline=dict(n=100, success_once=.93, success_at_end=.72, not_obstacle_result=True),
        scientific_limitations='Single training seed exploratory; official baseline ACT is not claimed to have an official pretrained ACT checkpoint. Later stage budgets/source/data gates must be registered before those stages start.')
    save('artifacts/rl_protocol.json', protocol)
    names=['common.py','legacy_control.py','official_ppo.py','obstacle_env.py','env_factory.py','train_ppo.py','run_pipeline.py','vendor/official_ppo.pt',
           'vendor/physx_library_receipt.json','vendor/physx/libPhysXGpu_64.so','vendor/wheel_manifest.json',
           'vendor/original_demo_source/mani_skill/agents/controllers/utils/kinematics.py']
    save('artifacts/rl_source_manifest.json', dict(protocol_sha256=sha(ROOT/'artifacts/rl_protocol.json'), files={n:sha(ROOT/n) for n in names}, registered_beijing=now()))
    save('artifacts/rl_registration.json', dict(status='registered', optimizer_updates_at_registration=0, source_manifests=['artifacts/rl_source_manifest.json'],
         protocol_sha256=sha(ROOT/'artifacts/rl_protocol.json'), all_interface_gates_passed=True, registered_beijing=now()))
    print('PPO obstacle training registered', sha(ROOT/'artifacts/rl_protocol.json'), flush=True)


if __name__ == '__main__':
    main()
