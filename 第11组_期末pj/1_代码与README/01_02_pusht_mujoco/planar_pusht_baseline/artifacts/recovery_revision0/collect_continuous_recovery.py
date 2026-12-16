"""One actual continuous expert branch per fresh D1 training parent."""
import concurrent.futures
import multiprocessing
import os
import time
import numpy as np
import torch
from dp_common import ROOT, Env, coverage, initialize, load_dp, oscillation, read, save, sha, wrap
from recovery_data import CausalD1, causal_observation, ensure_recovery


def solve(task):
    # Spawned CPU planners never initialize a policy or use a physical GPU.
    os.environ['CUDA_VISIBLE_DEVICES']=''
    torch.set_num_threads(1)
    from recovery_oracle import plan_task
    return plan_task(task)


def pose_errors(state, goal):
    return float(np.linalg.norm(state[2:4]-goal[:2])), float(abs(wrap(state[4]-goal[2])))


def parent_batch(policy, seeds, partition, spec, offset):
    envs=[];items=[]
    policy.model.reset()
    policy.model.kwargs['generator']=torch.Generator(device='cuda').manual_seed(20261107+offset)
    all_seeds=spec[partition+'_parent_seeds']; halfway=len(all_seeds)//2
    for seed in seeds:
        env=Env(legacy=True,render_action=False,render_size=96);env.seed(seed);state=env.reset()
        frame=env.render('rgb_array');pos=all_seeds.index(seed)
        envs.append(env)
        items.append(dict(seed=seed,partition=partition,initial=state.tolist(),state=state,
            frame=frame,images=[frame.copy(),frame.copy()],pushers=[state[:2].copy(),state[:2].copy()],
            trace=[],pre_frames=[],post_frames=[],candidate=None,done=False,
            stratum=[.70,.90] if pos<halfway else [.90,.95]))
    for t in range(spec['parent_rollout']['max_steps']):
        if t%8==0:
            with torch.inference_mode():
                commands=policy.predict(causal_observation([x['images'] for x in items],[x['pushers'] for x in items],'cuda'))
        for env,it,block in zip(envs,items,commands):
            if it['done']:continue
            pre=it['state'].copy();snap=env.snapshot();pre_cov=coverage(env)
            command=block[t%8].astype(float)
            if it['candidate'] is None and t>=16 and it['stratum'][0]<=pre_cov<it['stratum'][1]:
                it['candidate']=dict(step=t,coverage=pre_cov,state=pre.tolist(),snapshot=snap,
                    DP_action_xy=command.tolist(),stratum=it['stratum'])
            state,_,done,_=env.step(command);frame=env.render('rgb_array');cov=coverage(env)
            it['trace'].append(dict(step=t,pre_state=pre.tolist(),post_state=state.tolist(),
                command=command.tolist(),pre_coverage=pre_cov,coverage=cov,snapshot_pre=snap,snapshot=env.snapshot()))
            it['pre_frames'].append(it['frame']);it['post_frames'].append(frame.copy())
            it['images']=[it['images'][-1],frame.copy()];it['pushers']=[it['pushers'][-1],state[:2].copy()]
            it.update(state=state,frame=frame,done=bool(done))
        if t%30==0 or all(it['done'] for it in items):
            save(ROOT/'recovery/parent_rollouts/progress.json',dict(partition=partition,batch_seeds=seeds,
                control_step=t+1,total_control_steps=300,updated_unix=time.time()))
            print(dict(phase='D1_parent_prefix',partition=partition,seeds=seeds,control_step=t+1),flush=True)
        if all(it['done'] for it in items):break
    for env,it in zip(envs,items):
        path=ROOT/'recovery/parent_rollouts'/partition/f"seed_{it['seed']}"
        save(path.with_suffix('.json'),dict(seed=it['seed'],partition=partition,initial_state=it['initial'],
            D1_checkpoint_sha256=spec['D1_parent']['checkpoint_sha256'],candidate=it['candidate'],
            trace=it['trace'],observation_permission='causal RGB[t-1,t], pusher[t-1,t]',
            success=it['done'],max_coverage=max(r['coverage'] for r in it['trace'])))
        np.savez_compressed(path.with_suffix('.npz'),images_pre=np.stack(it['pre_frames']),
            images_post=np.stack(it['post_frames']))
        env.close()
    return items


def fork_parent(it, spec):
    candidate=it['candidate'];t=candidate['step']
    env=Env(legacy=True,render_action=False,render_size=96);env.seed(it['seed']);state=env.reset()
    initial=state.copy();previous=env.render('rgb_array');prior_pusher=state[:2].copy()
    for row in it['trace'][:t]:
        previous=env.render('rgb_array');prior_pusher=state[:2].copy()
        state,_,_,_=env.step(np.asarray(row['command'],float))
    frame=env.render('rgb_array')
    state_error=float(np.max(np.abs(state-np.asarray(candidate['state']))))
    frame_error=float(np.abs(frame.astype(float)-it['pre_frames'][t].astype(float)).mean())
    assert state_error<=spec['quality_gate']['prefix_replay_state_error_max']
    assert frame_error<=spec['quality_gate']['prefix_replay_RGB_mae_max']
    return dict(env=env,parent=it,initial_state=state.tolist(),initial_snapshot=env.snapshot(),initial_coverage=coverage(env),
        state=state,images=[previous,frame],pushers=[prior_pusher,state[:2].copy()],
        frames=[previous,frame],pusher_history=[prior_pusher,state[:2].copy()],trace=[],
        previous=np.asarray(it['trace'][t-1]['command'],float),first_success=None,stable=0,done=False,
        prefix_replay_state_error=state_error,prefix_replay_RGB_mae=frame_error)


def expert_batch(policy, parents, partition, spec, offset, pool):
    active=[fork_parent(it,spec) for it in parents if it['candidate'] is not None]
    if not active:return []
    policy.model.reset()
    policy.model.kwargs['generator']=torch.Generator(device='cuda').manual_seed(2026110700+offset)
    started=time.time()
    for k in range(spec['expert']['max_control_steps']):
        if k%8==0:
            with torch.inference_mode():
                commands=policy.predict(causal_observation([x['images'] for x in active],[x['pushers'] for x in active],'cuda'))
        futures={}
        for i,it in enumerate(active):
            if it['done']:continue
            dp=commands[i,k%8].astype(float)
            futures[i]=pool.submit(solve,dict(snapshot=it['env'].snapshot(),previous_command=it['previous'].tolist(),
                DP_action=dp.tolist(),rng_seed=20261107+it['parent']['seed']*100+k))
        for i,future in futures.items():
            it=active[i];env=it['env'];teacher=future.result();command=np.asarray(teacher['action_xy'],float)
            assert np.isfinite(command).all() and np.all((command>=0)&(command<=512))
            change=float(np.linalg.norm(command-it['previous']))
            assert change<=spec['quality_gate']['command_change_px_max']
            pre=it['state'].copy();snap=env.snapshot();pre_cov=coverage(env)
            state,_,_,_=env.step(command);frame=env.render('rgb_array');cov=coverage(env)
            diff=state-np.asarray(teacher['predicted_next_snapshot']['state']);diff[4]=wrap(diff[4])
            distance,angle=pose_errors(state,env.goal_pose)
            aligned=bool(cov>=.95 and distance<=8 and angle<=np.deg2rad(5))
            if aligned and it['first_success'] is None:it['first_success']=k+1
            it['stable']=it['stable']+1 if aligned else 0
            row=dict(step=k,parent_seed=it['parent']['seed'],parent_step=it['parent']['candidate']['step'],
                source_step=it['parent']['candidate']['step']+k,pre_state=pre.tolist(),post_state=state.tolist(),
                command=command.tolist(),actual_executed_target_xy=command.tolist(),
                DP_action_xy=commands[i,k%8].tolist(),Oracle_action_xy=teacher['action_xy'],
                previous_command_xy=it['previous'].tolist(),command_change_px=change,
                pusher_xy=pre[:2].tolist(),position_error_xy=(pre[2:4]-env.goal_pose[:2]).tolist(),
                angle_error_rad=float(wrap(pre[4]-env.goal_pose[2])),
                block_velocity_xy=snap['block_velocity'],block_angular_velocity_rad_s=snap['block_angular_velocity'],
                pre_coverage=pre_cov,coverage=cov,initial_coverage=it['initial_coverage'],translation_px=distance,rotation_deg=float(np.rad2deg(angle)),
                snapshot_pre=snap,snapshot=env.snapshot(),oracle_prediction=teacher,
                one_step_position_error_px=float(np.linalg.norm(diff[:4])),one_step_angle_error_rad=float(abs(diff[4])),
                RGB_history_indices=[k,k+1],pusher_T_contacts=env.pusher_contacts)
            it['trace'].append(row);it['frames'].append(frame.copy());it['pusher_history'].append(state[:2].copy())
            it['images']=[it['images'][-1],frame.copy()];it['pushers']=[it['pushers'][-1],state[:2].copy()]
            it.update(state=state,previous=command)
            it['done']=bool(it['stable']>=spec['expert']['minimum_stable_steps'] and
                it['first_success'] is not None and k+1-it['first_success']>=spec['expert']['post_first_success_minimum_real_steps'])
        if k%8==0 or all(x['done'] for x in active):
            batch=dict(phase='continuous_privileged_expert',partition=partition,parent_seeds=[x['parent']['seed'] for x in active],
                control_step=k+1,max_control_steps=96,expert_steps=sum(len(x['trace']) for x in active),
                completed_in_batch=sum(x['done'] for x in active),batch_size=len(active),updated_unix=time.time(),
                elapsed_seconds=time.time()-started,expert_beta=1.0,training_started=False)
            save(ROOT/'recovery/expert_batch_progress.json',batch);print(batch,flush=True)
        if all(x['done'] for x in active):break
    results=[]
    oracle_sha=sha(ROOT/'recovery_oracle.py')
    for it in active:
        seed=it['parent']['seed'];folder=ROOT/'recovery/branches'/partition/f'seed_{seed}'
        rows=it['trace'];path=folder.with_suffix('.npz')
        arrays={name:np.asarray([r[key] for r in rows]) for name,key in [
            ('pusher_xy','pusher_xy'),('position_error_xy','position_error_xy'),('angle_error_rad','angle_error_rad'),
            ('block_velocity_xy','block_velocity_xy'),('block_angular_velocity','block_angular_velocity_rad_s'),
            ('DP_action_xy','DP_action_xy'),('Oracle_action_xy','Oracle_action_xy'),
            ('executed_action_xy','actual_executed_target_xy'),('previous_command_xy','previous_command_xy'),
            ('pre_state','pre_state'),('post_state','post_state'),('coverage','pre_coverage')]}
        arrays.update(RGB_history=np.stack(it['frames']),pusher_history=np.asarray(it['pusher_history']))
        path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**arrays)
        result=dict(parent_seed=seed,partition=partition,steps=len(rows),success=bool(it['done']),
            parent_step=it['parent']['candidate']['step'],initial_state=it['initial_state'],initial_snapshot=it['initial_snapshot'],
            parent_D1_action_xy=it['parent']['candidate']['DP_action_xy'],D1_checkpoint_sha256=spec['D1_parent']['checkpoint_sha256'],
            oracle_source_sha256=oracle_sha,recovery_protocol_sha256=sha(ROOT/'artifacts/recovery_protocol.json'),
            prefix_replay_state_error=it['prefix_replay_state_error'],prefix_replay_RGB_mae=it['prefix_replay_RGB_mae'],
            trace=rows,arrays_sha256=sha(path),data_permission='privileged teacher labels; actor RGB and pusher only',
            first_success_step=it['first_success'],final_stable_steps=it['stable'],expert_beta=1.0,
            metrics=oscillation(it['initial_state'],rows),final_test_used=False)
        save(folder.with_suffix('.json'),result)
        results.append({k:result[k] for k in ['parent_seed','partition','steps','success']});it['env'].close()
    return results


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='4'
    initialize();spec=ensure_recovery()
    assert read(ROOT/'artifacts/recovery_interface_audit.json')['status']=='PASS'
    assert not (ROOT/'recovery/collection_complete.json').exists()
    # Do not silently reuse partially written experimental trajectories.
    assert not list((ROOT/'recovery/branches').glob('*/*.json')), 'Partial collection requires an explicit provenance-preserving resume'
    model,_=load_dp(spec['D1_parent']['checkpoint']);policy=CausalD1(model)
    rows=[];attempts=[];started=time.time();offset=0
    with concurrent.futures.ProcessPoolExecutor(max_workers=spec['expert']['cpu_workers'],
            mp_context=multiprocessing.get_context('spawn')) as pool:
        for partition in ['train','quality']:
            seeds=spec[partition+'_parent_seeds']
            for start in range(0,len(seeds),5):
                group=seeds[start:start+5]
                parents=parent_batch(policy,group,partition,spec,offset)
                attempts.extend(dict(seed=x['seed'],partition=partition,eligible=x['candidate'] is not None,
                    coverage_stratum=x['stratum'],candidate=x['candidate']) for x in parents)
                rows.extend(expert_batch(policy,parents,partition,spec,offset,pool));offset+=5
                progress=dict(parent_rollouts_completed=len(attempts),parent_rollouts_total=100,
                    eligible_parents=sum(x['eligible'] for x in attempts),expert_branches_completed=len(rows),
                    successful_recoveries=sum(x['success'] for x in rows),expert_steps=sum(x['steps'] for x in rows),
                    current_partition=partition,expert_beta=1.0,DAgger_iteration=None,
                    elapsed_seconds=time.time()-started,updated_unix=time.time(),training_started=False,final_test_used=False)
                save(ROOT/'recovery/parent_manifest.json',dict(parents=attempts))
                save(ROOT/'recovery/progress.json',progress);print(progress,flush=True)
    save(ROOT/'recovery/collection_complete.json',dict(status='complete',progress=progress,
        branches=rows,protocol_sha256=sha(ROOT/'artifacts/recovery_protocol.json'),final_test_used=False))


if __name__=='__main__':main()
