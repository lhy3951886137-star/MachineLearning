"""Apply immutable recovery quality gates; publish training indices only on PASS."""
import numpy as np
import torch
from dp_common import ROOT, load_dp, read, save, sha, wrap
from recovery_data import action_indices, ensure_recovery


def main():
    spec=ensure_recovery();gate=spec['quality_gate']
    complete=read(ROOT/'recovery/collection_complete.json')
    assert complete['status']=='complete' and complete['protocol_sha256']==sha(ROOT/'artifacts/recovery_protocol.json')
    parents=read(ROOT/'recovery/parent_manifest.json')['parents']
    assert {x['seed'] for x in parents}==set(spec['train_parent_seeds']+spec['quality_parent_seeds'])
    model,_=load_dp(spec['D1_parent']['checkpoint'],device='cpu');normalizer=model.normalizer['action']
    windows=[];full16=[];high=[];fine=[];successes={'train':[],'quality':[]};eligible={'train':0,'quality':0}
    positions=[];angles=[];outside=0;coordinates=0;roundtrip=0.;max_change=0.;bins=np.zeros(4,dtype=int)
    summaries=[]
    for item in parents:
        part=item['partition'];seed=item['seed'];assert seed in spec[part+'_parent_seeds']
        if not item['eligible']:continue
        eligible[part]+=1
        file=ROOT/'recovery/branches'/part/f'seed_{seed}.json';branch=read(file);path=file.with_suffix('.npz')
        assert branch['arrays_sha256']==sha(path)
        assert branch['D1_checkpoint_sha256']==spec['D1_parent']['checkpoint_sha256']
        assert branch['oracle_source_sha256']==sha(ROOT/'recovery_oracle.py')
        assert branch['recovery_protocol_sha256']==sha(ROOT/'artifacts/recovery_protocol.json')
        assert branch['parent_seed']==seed and branch['partition']==part
        assert branch['prefix_replay_state_error']<=gate['prefix_replay_state_error_max']
        assert branch['prefix_replay_RGB_mae']<=gate['prefix_replay_RGB_mae_max']
        trace=branch['trace'];n=len(trace);assert n==branch['steps']
        assert n<=spec['expert']['max_control_steps'] and n>0
        with np.load(path) as z:
            assert len(z['RGB_history'])==n+2 and z['RGB_history'].shape[1:]==(96,96,3)
            assert len(z['pusher_history'])==n+2
            for key in z.files:assert np.isfinite(z[key]).all(),(seed,key)
            assert np.array_equal(z['executed_action_xy'],z['Oracle_action_xy'])
            assert np.array_equal(z['executed_action_xy'],np.asarray([r['command'] for r in trace]))
            assert np.array_equal(z['post_state'][:-1],z['pre_state'][1:]),'Discontinuous expert trajectory'
            assert np.array_equal(z['pusher_history'][1:-1],z['pusher_xy'])
            assert np.array_equal(z['pusher_xy'],z['pre_state'][:,:2])
            expected_error=z['pre_state'][:,2:4]-np.array([256.,256.])
            assert np.max(np.abs(z['position_error_xy']-expected_error))<1e-8
            assert np.max(np.abs(z['angle_error_rad']-wrap(z['pre_state'][:,4]-np.pi/4)))<1e-8
            prefix=ROOT/'recovery/parent_rollouts'/part/f'seed_{seed}.npz'
            t0=branch['parent_step']
            with np.load(prefix) as pp:
                assert np.array_equal(z['RGB_history'][0],pp['images_post'][t0-1])
                assert np.array_equal(z['RGB_history'][1],pp['images_pre'][t0])
            for j,r in enumerate(trace):
                assert r['step']==j and r['source_step']==t0+j and r['parent_seed']==seed
                assert r['RGB_history_indices']==[j,j+1]
                assert np.array_equal(z['block_velocity_xy'][j],r['snapshot_pre']['block_velocity'])
                assert z['block_angular_velocity'][j]==r['snapshot_pre']['block_angular_velocity']
                assert np.array_equal(z['DP_action_xy'][j],r['DP_action_xy'])
                positions.append(r['one_step_position_error_px']);angles.append(r['one_step_angle_error_rad'])
            delta=np.linalg.norm(z['executed_action_xy']-z['previous_command_xy'],axis=-1)
            max_change=max(max_change,float(delta.max()))
            action=torch.from_numpy(z['executed_action_xy'].astype(np.float32))
            normalized=normalizer.normalize(action)
            outside+=int((normalized.abs()>1.00001).sum());coordinates+=normalized.numel()
            roundtrip=max(roundtrip,float((normalizer.unnormalize(normalized)-action).abs().max()))
            independently_success=bool(branch['final_stable_steps']>=8 and branch['first_success_step'] is not None and
                n-branch['first_success_step']>=16 and all(r['coverage']>=.95 and r['translation_px']<=8 and r['rotation_deg']<=5 for r in trace[-8:]))
            assert branch['success']==independently_success
            if independently_success:successes[part].append(seed)
            if part=='train' and independently_success:
                for t in range(n):
                    ids,valid=action_indices(t,n)
                    assert ids[1]==t and valid[1]
                    assert np.array_equal(z['executed_action_xy'][ids[valid]],z['executed_action_xy'][t-1+np.arange(16)[valid]])
                    if z['coverage'][t]<.7 or valid.sum()<8:continue
                    window=dict(parent_seed=seed,decision=t,path=str(path.relative_to(ROOT)),coverage=float(z['coverage'][t]),
                        position_error_px=float(np.linalg.norm(z['position_error_xy'][t])),
                        angle_error_rad=float(z['angle_error_rad'][t]),valid_actions=int(valid.sum()))
                    windows.append(window)
                    if valid.all():
                        full16.append(window)
                        if window['coverage']>=.9:high.append(window)
                        if .9<=window['coverage']<.95:fine.append(window)
                bins+=np.histogram(z['coverage'],bins=[.7,.8,.9,.95,1.00001])[0]
            summaries.append(dict(parent_seed=seed,partition=part,success=independently_success,steps=n,
                initial_coverage=float(z['coverage'][0]),max_coverage=max(r['coverage'] for r in trace),
                final_coverage=trace[-1]['coverage'],metrics=branch['metrics']))
    rate={p:len(successes[p])/max(1,eligible[p]) for p in eligible}
    high_parents=sorted({w['parent_seed'] for w in high})
    conditions=dict(full16_windows=len(full16)>=gate['minimum_full16_training_windows'],
        successful_training_parents=len(successes['train'])>=gate['minimum_successful_training_parents'],
        high_coverage_windows=len(high)>=gate['minimum_full16_coverage_ge90_windows'],
        high_coverage_parents=len(high_parents)>=gate['minimum_ge90_training_parents'],
        active_fine_alignment_windows=len(fine)>=gate['minimum_full16_coverage90_to95_windows'],
        eligible_quality_parents=eligible['quality']>=gate['minimum_eligible_quality_parents'],
        train_recovery_success_rate=rate['train']>=gate['train_recovery_success_rate_min'],
        quality_recovery_success_rate=rate['quality']>=gate['quality_recovery_success_rate_min'],
        mean_position_error=bool(positions) and np.mean(positions)<=gate['mean_one_step_position_error_px_max'],
        p95_position_error=bool(positions) and np.quantile(positions,.95)<=gate['p95_one_step_position_error_px_max'],
        mean_angle_error=bool(angles) and np.mean(angles)<=gate['mean_one_step_angle_error_rad_max'],
        p95_angle_error=bool(angles) and np.quantile(angles,.95)<=gate['p95_one_step_angle_error_rad_max'],
        command_rate=max_change<=gate['command_change_px_max'],normalizer_roundtrip=roundtrip<=gate['normalizer_roundtrip_px_max'],
        frozen_action_limits=outside/max(1,coordinates)<=gate['fraction_action_coordinates_outside_frozen_limits_max'],
        group_isolation=not(set(spec['train_parent_seeds'])&set(spec['quality_parent_seeds'])))
    conditions={k:bool(v) for k,v in conditions.items()};passed=all(conditions.values())
    report=dict(status='PASS' if passed else 'FAILED_QUALITY_GATE',conditions=conditions,
        failed_gates=[k for k,v in conditions.items() if not v],thresholds=gate,
        eligible_parents=eligible,successful_parent_counts={k:len(v) for k,v in successes.items()},recovery_success_rates=rate,
        training_windows=len(windows),full16_training_windows=len(full16),full16_coverage_ge90_windows=len(high),
        full16_coverage90_to95_windows=len(fine),ge90_training_parents=high_parents,
        coverage_bins=['.70-.80','.80-.90','.90-.95','.95-1'],coverage_counts=bins.tolist(),
        mean_one_step_position_error_px=float(np.mean(positions)) if positions else None,
        p95_one_step_position_error_px=float(np.quantile(positions,.95)) if positions else None,
        mean_one_step_angle_error_rad=float(np.mean(angles)) if angles else None,
        p95_one_step_angle_error_rad=float(np.quantile(angles,.95)) if angles else None,
        maximum_command_change_px=max_change,normalizer_roundtrip_px=roundtrip,
        fraction_action_coordinates_outside_frozen_limits=outside/max(1,coordinates),
        continuous_executed_labels_verified=True,RGB_prefix_and_causal_history_verified=True,
        quality_parent_data_used_for_training=False,truth_actor_inputs=False,final_test_used=False,
        protocol_sha256=sha(ROOT/'artifacts/recovery_protocol.json'),training_started=False)
    save(ROOT/'recovery/quality_report.json',report)
    save(ROOT/'artifacts/recovery_episode_statistics.json',dict(episodes=summaries,final_test_used=False))
    if passed:
        save(ROOT/'recovery/training_index.json',dict(windows=windows,source='successful training920000 expert branches only',
            balanced_by_parent_required=True,protocol_sha256=report['protocol_sha256']))
    save(ROOT/'artifacts/recovery_data_decision.json',dict(accepted=passed,observed=report,
        next='register equal-budget D1C/D2' if passed else 'needs_attention; no recovery fine-tuning',final_test_used=False))
    print(report,flush=True)


if __name__=='__main__':main()
