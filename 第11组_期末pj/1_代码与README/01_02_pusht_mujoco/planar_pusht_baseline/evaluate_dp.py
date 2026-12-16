"""Same simulator/initial states/metrics for frozen ACT and standard CNN DP."""
import argparse
import csv
import time
import numpy as np
import torch
from dp_common import (ROOT, BASE, Env, ACT, coverage, encode_state, initialize, load_dp,
                       load_public, oscillation, read, save, sha, wrap)


@torch.inference_mode()
def evaluate(policy, seeds, folder, *, kind='dp', stats=None, checkpoint_sha=None, record=True, batch_size=5, max_steps=300):
    folder.mkdir(parents=True,exist_ok=True)
    policy.eval()
    rows=[]
    device=next(policy.parameters()).device
    if kind!='dp':
        mean=np.asarray(stats['state_mean'],np.float32);std=np.asarray(stats['state_std'],np.float32)
        am=np.asarray(stats['action_mean'],np.float32);ast=np.asarray(stats['action_std'],np.float32)
    started=time.time()
    for offset in range(0,len(seeds),batch_size):
        group=seeds[offset:offset+batch_size]
        if kind=='dp':
            policy.reset()
            policy.kwargs['generator']=torch.Generator(device=device).manual_seed(20261104+offset)
        envs=[];states=[];frames=[];items=[]
        for seed in group:
            env=Env(legacy=True,render_action=False,render_size=96);env.seed(int(seed));state=env.reset()
            frame=env.render('rgb_array');cov=coverage(env)
            envs.append(env);states.append(state);frames.append(frame)
            items.append(dict(initial=state.tolist(),initial_snapshot=env.snapshot(),seed=int(seed),done=False,best=cov,
                              initial_coverage=cov,history_images=[frame.copy(),frame.copy()],
                              history_pusher=[state[:2].copy(),state[:2].copy()],
                              trace=[],pre_frames=[],post_frames=[],calls=0,latency_ms=0.))
        for t in range(max_steps):
            if t%8==0:
                torch.cuda.synchronize();start=time.perf_counter()
                if kind=='dp':
                    obs=dict(image=torch.from_numpy(np.stack([it['history_images'] for it in items]).transpose(0,1,4,2,3).copy()).to(device).float()/255,
                             agent_pos=torch.from_numpy(np.stack([it['history_pusher'] for it in items]).astype(np.float32)).to(device))
                    result=policy.predict_action(obs)
                    # Official two-observation policy returns indices1:9, not0:8.
                    assert torch.equal(result['action'],result['action_pred'][:,1:9])
                    commands=result['action'].float().cpu().numpy()
                else:
                    obs=torch.from_numpy((encode_state(np.asarray(states))-mean)/std).to(device)
                    image=None
                    if kind=='rgb':
                        obs=obs[:,:2]
                        image=torch.from_numpy(np.stack(frames).transpose(0,3,1,2).copy()).to(device)
                    commands=(policy(obs,image)[0].float().cpu().numpy()*ast+am)[:,:8]
                torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
                assert commands.shape==(len(group),8,2) and np.isfinite(commands).all()
                for it in items:
                    if not it['done']:it['calls']+=1;it['latency_ms']+=ms
            for i,(env,it) in enumerate(zip(envs,items)):
                if it['done']:continue
                pre=np.asarray(states[i]).copy();frame_pre=frames[i].copy();snap=env.snapshot()
                command=np.clip(commands[i,t%8],0,512).astype(float)
                state,_,done,_=env.step(command);frame=env.render('rgb_array');cov=coverage(env)
                row=dict(step=t,pre_state=pre.tolist(),post_state=state.tolist(),command=command.tolist(),
                         query_step=t-t%8,chunk_executed_index=t%8,trajectory_index=(1+t%8 if kind=='dp' else t%8),
                         coverage=cov,initial_coverage=it['initial_coverage'],
                         translation_px=float(np.linalg.norm(state[2:4]-env.goal_pose[:2])),
                         rotation_deg=float(abs(wrap(state[4]-env.goal_pose[2]))*180/np.pi),
                         pusher_T_contacts=env.pusher_contacts,snapshot_pre=snap,snapshot=env.snapshot())
                it['trace'].append(row)
                if record:it['pre_frames'].append(frame_pre);it['post_frames'].append(frame.copy())
                it['history_images']=[it['history_images'][-1],frame.copy()]
                it['history_pusher']=[it['history_pusher'][-1],state[:2].copy()]
                it['best']=max(it['best'],cov);it['done']=bool(done)
                states[i]=state;frames[i]=frame
            if all(it['done'] for it in items):break
        for env,it in zip(envs,items):
            last=it['trace'][-1]
            row=dict(env_seed=it['seed'],success=int(it['done']),max_coverage=it['best'],final_coverage=last['coverage'],
                     final_translation_px=last['translation_px'],final_rotation_deg=last['rotation_deg'],
                     inference_calls=it['calls'],inference_latency_ms=it['latency_ms']/it['calls'],
                     **oscillation(it['initial'],it['trace']))
            rows.append(row)
            save(folder/f"seed_{it['seed']}.json",dict(summary=row,initial_state=it['initial'],initial_snapshot=it['initial_snapshot'],
                 checkpoint_sha256=checkpoint_sha,kind=kind,precision='float32',batch_seeds=group,
                 observation_permission='RGB[t-1,t] and pusher[t-1,t]' if kind=='dp' else kind,trace=it['trace']))
            if record:
                np.savez_compressed(folder/f"seed_{it['seed']}.npz",images_pre=np.stack(it['pre_frames']),post_frames96=np.stack(it['post_frames']))
            env.close()
        save(folder/'progress.json',dict(completed=len(rows),total=len(seeds),kind=kind,elapsed_seconds=time.time()-started,updated_unix=time.time()))
        print(dict(completed=len(rows),total=len(seeds),kind=kind),flush=True)
    numeric=[k for k,v in rows[0].items() if k!='env_seed' and isinstance(v,(float,int))]
    summary=dict(n=len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in numeric})
    save(folder/'summary.json',summary)
    with (folder/'episodes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['D0','D1','A0','A1'],required=True)
    p.add_argument('--cohort',choices=['smoke','acceptance','development'],default='acceptance');p.add_argument('--checkpoint')
    a=p.parse_args();initialize();spec=read(ROOT/'artifacts/protocol.json')
    assert __import__('os').environ.get('CUDA_VISIBLE_DEVICES') in ['4','7']
    folder=ROOT/'outputs'/a.model/a.cohort
    digest=sha(a.checkpoint) if a.checkpoint else None;stats=None;kind='dp'
    if a.model=='D0':
        digest=read(ROOT/'artifacts/public_checkpoint_source.json')['sha256'];model,cfg=load_dp(ROOT/'public/D0_ema.pt')
    elif a.model=='D1':model,cfg=load_dp(a.checkpoint)
    else:
        kind='rgb' if a.model=='A0' else 'state'
        entry=spec['checkpoints'][f'{kind}_n164_k16_s0'];digest=sha(entry['path']);assert digest==entry['sha256']
        c=torch.load(entry['path'],map_location='cpu',weights_only=False);stats=c['stats']
        model=ACT(c['config'],pretrained=False).cuda().float().eval();model.load_state_dict(c['model'])
    seeds=spec[{'smoke':'smoke_seeds','acceptance':'public_acceptance_seeds','development':'development_seeds'}[a.cohort]]
    max_steps=16 if a.cohort=='smoke' else 300
    manifest=dict(checkpoint_sha256=digest,seeds=seeds,kind=kind,batch_size=5,max_steps=max_steps,protocol_sha256=sha(ROOT/'artifacts/protocol.json'))
    if (folder/'summary.json').exists():
        assert read(folder/'input_manifest.json')==manifest
        return
    save(folder/'input_manifest.json',manifest)
    print(evaluate(model,seeds,folder,kind=kind,stats=stats,checkpoint_sha=digest,max_steps=max_steps),flush=True)


if __name__=='__main__':main()
