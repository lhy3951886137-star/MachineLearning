"""Freeze collection, provenance and quality gates before any recovery sample."""
import datetime
from dp_common import ROOT, BASE, read, save, sha
from geometry_model import ensure_sources


FILES = ['recovery_oracle.py','recovery_data.py','register_recovery.py',
         'audit_recovery_interface.py','collect_continuous_recovery.py',
         'audit_continuous_recovery.py','run_recovery_stage.py','monitor_recovery.py']


def main():
    ensure_sources()
    assert read(ROOT/'runs/D3_predicted_keypoint_dp_s42/train_complete.json')['steps'] == 930250
    assert read(ROOT/'artifacts/geometry_decision.json')['status'] == 'complete'
    assert read(ROOT/'artifacts/stage1_decision.json')['accepted']
    oracle_reference=(BASE/'round3_20261103/oracle_mpc.py').read_text()
    adapted_reference=oracle_reference.replace('from common import Env,coverage,wrap','from dp_common import Env,coverage,wrap').replace('Env(legacy=False','Env(legacy=True').replace("task['ACT_action']","task['DP_action']")
    assert (ROOT/'recovery_oracle.py').read_text()==adapted_reference, 'Unexpected Oracle algorithm change'
    state = read(ROOT/'artifacts/round4_status.json')
    assert state['status'] in ['awaiting_stage_continuation','running','needs_attention','failed']
    frozen = read(ROOT/'artifacts/D1_frozen_after_training.json')
    assert sha(frozen['checkpoint']) == frozen['checkpoint_sha256']
    frozen_d3=read(ROOT/'geometry/frozen_D3.json')
    frozen_predictor=read(ROOT/'geometry/frozen_predictor.json')
    original_act=read(BASE/'round3_20261103/artifacts/protocol.json')['checkpoints']
    assert len(original_act)==6
    for entry in original_act.values():assert sha(entry['path'])==entry['sha256']
    original = read(ROOT/'artifacts/protocol.json')
    config = dict(
        name='Continuous Oracle MPC Near-Goal recovery from frozen D1 visited states',
        parent_protocol_sha256=sha(ROOT/'artifacts/protocol.json'),
        geometry_protocol_sha256=sha(ROOT/'artifacts/geometry_protocol.json'),
        physical_gpus=[4,7],inference_gpu=4,concurrent_training_limit=1,
        training_started=False,new_training_tasks_registered=False,final_test_used=False,
        D1_parent={k:frozen[k] for k in ['checkpoint','checkpoint_sha256','epoch']},
        D3_frozen={k:frozen_d3[k] for k in ['checkpoint','checkpoint_sha256']},
        predictor_frozen={k:frozen_predictor[k] for k in ['checkpoint','checkpoint_sha256']},
        original_ACT_frozen=original_act,
        original_split_sha256=original['original_split_sha256'],
        train_parent_seeds=list(range(920000,920080)),quality_parent_seeds=list(range(921000,921020)),
        audit_seeds=[929900,929901],
        forbidden_seed_families=[100000,610000,620000,710000,830000,840000,910000],
        group_rule='920000 train, 921000 quality-only; no recovery quality parent may enter D2',
        parent_rollout=dict(batch_size=5,max_steps=300,K=16,H=8,DDPM=100,
            observation='causal RGB[t-1,t] and measured pusher[t-1,t]',
            rng_seed_base=20261107,
            candidate='earliest pre-action state after step16 in assigned coverage stratum; no fallback',
            strata='first half of each partition .70<=coverage<.90; second half .90<=coverage<.95',
            branch_count_per_parent=1,
            branch_restore='replay exact D1 commands from original seed, preserving solver contact history'),
        expert=dict(reference='round3 joint pose/velocity contact-aware Oracle MPC',
            adaptations='only import dp_common unified Env, legacy=True, and rename ACT_action input to DP_action',
            observation_permission='privileged true pose/velocity teacher; never a pure-RGB deployed result',
            cpu_workers=8,max_control_steps=96,max_target_change_px=20,
            shadow_D1='fresh causal query at expert entry, then H8 cache on actual expert observations every8 local steps; parent DP action separately recorded',
            success='coverage>=.95, translation<=8px, abs angle<=5deg for final8 steps',
            post_first_success_minimum_real_steps=16,minimum_stable_steps=8,
            records=['RGB[t-1,t]','pusher_xy','relative_position_error_xy','angle_error_rad',
                     'block_velocity_xy','block_angular_velocity_rad_s','current_DP_action_xy',
                     'Oracle_correction_xy','actual_executed_target_xy','previous_actual_target_xy',
                     'parent_seed','parent_step','local_step','D1_model_SHA','Oracle_source_SHA',
                     'pre/post physics snapshots','one_step_prediction_error']),
        sequence=dict(horizon=16,observation_steps=2,first_executed_action_index=1,
            labels='actual commands from one uninterrupted expert branch, never isolated DAgger labels',
            padding='mask future padding and pre-expert action at index0; no cross-branch samples',
            deployment_truth_inputs=False,normalizer='reuse frozen D1 train164 normalizer; no refit'),
        quality_gate=dict(minimum_full16_training_windows=500,minimum_successful_training_parents=20,
            minimum_full16_coverage_ge90_windows=100,minimum_ge90_training_parents=10,
            minimum_full16_coverage90_to95_windows=30,
            minimum_eligible_quality_parents=5,train_recovery_success_rate_min=.5,
            quality_recovery_success_rate_min=.5,
            mean_one_step_position_error_px_max=1.,p95_one_step_position_error_px_max=2.,
            mean_one_step_angle_error_rad_max=.02,p95_one_step_angle_error_rad_max=.05,
            command_change_px_max=20.0001,normalizer_roundtrip_px_max=.0001,
            fraction_action_coordinates_outside_frozen_limits_max=.01,
            finite_records=True,strict_parent_group_isolation=True,
            prefix_replay_state_error_max=1e-6,prefix_replay_RGB_mae_max=.001),
        failure_rule='Preserve all trajectories and exact failed gates; do not lower thresholds or train D1C/D2',
        after_pass='Separately preregister equal-budget D1C pure-original and D2 original:recovery 1:1, same D1 start; serial only',
        final_rule='910000-910049 sealed until all included models/controllers frozen; single training seed exploratory')
    training_seeds=set(config['train_parent_seeds']);quality_seeds=set(config['quality_parent_seeds'])
    assert not(training_seeds & quality_seeds)
    for seed in training_seeds|quality_seeds:
        assert not any(base<=seed<base+10000 for base in config['forbidden_seed_families'])
    path = ROOT/'artifacts/recovery_protocol.json'
    if path.exists():
        assert read(path)['configuration'] == config, 'Immutable registered collection configuration'
    else:
        assert not (ROOT/'recovery/progress.json').exists(), 'Register before collection'
        save(path,dict(registered_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),configuration=config))
    manifest = dict(protocol_sha256=sha(path),files={n:sha(ROOT/n) for n in FILES},
        reference_files={'round3_20261103/oracle_mpc.py':sha(BASE/'round3_20261103/oracle_mpc.py')},
        original_source_manifest_sha256=sha(ROOT/'artifacts/source_manifest.json'),
        geometry_source_manifest_sha256=sha(ROOT/'artifacts/geometry_source_manifest.json'))
    mp=ROOT/'artifacts/recovery_source_manifest.json'
    if mp.exists():assert read(mp)==manifest,'Source repair requires preserved revision evidence'
    else:save(mp,manifest)
    print(dict(registered=True,protocol_sha256=sha(path),train_parents=80,quality_parents=20,training_started=False),flush=True)


if __name__=='__main__':main()
