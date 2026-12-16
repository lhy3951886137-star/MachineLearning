"""Independent-layout evaluation from frozen actors; no teacher fallback or safety planner."""
import argparse,time
import numpy as np
import torch
from common import ROOT,read,save,sha,verify,init_torch,beijing
from actor import Actor
from environment import ArmEnv
from data import statistics


def tensors(obs):
    assert set(obs)=={'state','images'}
    return dict(state=torch.from_numpy(obs['state'][None]).cuda(),images=torch.from_numpy(obs['images'].transpose(0,3,1,2).copy()[None]).cuda())


def rollout(actor,env,seed,layout=None,max_steps=240):
    obs=env.reset(seed,True,layout);initial=env.data.qpos.copy();initial_frame=obs['images'].copy()
    frames=[];posts=[];trace=[];times=[];commands=None;collision=False;self_collision=False;tcp_path=[]
    start=time.time();last=None
    for t in range(max_steps):
        if t%5==0:
            torch.cuda.synchronize();tic=time.perf_counter();commands=actor.predict(tensors(obs))[0].cpu().numpy();torch.cuda.synchronize()
            times.append((time.perf_counter()-tic)*1000);assert commands.shape==(50,7) and np.isfinite(commands).all()
        pre=obs['state'].copy();frames.append(obs['images']);obs,last=env.step(commands[t%5]);posts.append(obs['images'])
        collision|=last['obstacle_collision'];self_collision|=last['self_collision'];tcp_path.append(last['tcp'])
        trace.append({**last,'step':t,'environment_steps':last['step'],'pre_state':pre.tolist(),'post_state':obs['state'].tolist()})
        if collision or self_collision or last['success']:break
    assert all(trace[t]['pre_state']==trace[t-1]['post_state'] for t in range(1,len(trace)))
    assert np.array_equal(np.asarray(frames)[1:],np.asarray(posts)[:-1])
    metric=dict(seed=int(seed),success=int(last['success'] and not(collision or self_collision)),collision=int(collision or self_collision),
        obstacle_collision=int(collision),self_collision=int(self_collision),final_position_error_m=last['position_error_m'],
        minimum_position_error_m=min(r['position_error_m'] for r in trace),minimum_obstacle_clearance_m=min(r['minimum_obstacle_clearance_m'] for r in trace),
        steps=len(trace),tcp_path_length_m=float(np.linalg.norm(np.diff(np.asarray(tcp_path),axis=0),axis=1).sum()),
        joint_command_TV_rad=float(np.linalg.norm(np.diff(np.asarray([r['actual_command'] for r in trace]),axis=0),axis=1).sum()),
        mean_inference_ms=float(np.mean(times)),p95_inference_ms=float(np.quantile(times,.95)),wall_seconds=time.time()-start)
    assert np.isfinite(list(metric.values())).all()
    return dict(summary=metric,initial_qpos=initial.tolist(),layout=env.layout,trace=trace,actor_inputs='causal current RGB front/side, own7 joint positions/velocities, commanded3D goal; no obstacle truth'),np.asarray(frames),np.asarray(posts)


def evaluate(label):
    verify();init_torch();catalog=read(ROOT/'artifacts/frozen_models.json');entry=catalog['models'][label]
    if entry.get('alias_of'):return
    folder=ROOT/'evaluation'/label;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    checkpoint=ROOT/entry['checkpoint'];checkpoint=checkpoint if checkpoint.exists() else ROOT.parent.parent.parent/'2_模型权重/07_obstacle_avoidance/xarm7_act'/entry['checkpoint'];assert sha(checkpoint)==entry['checkpoint_sha256']
    actor=Actor(statistics()).cuda().float();actor.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=False)['actor'],strict=True);actor.eval()
    env=ArmEnv();rows=[]
    try:
        for seed in read(ROOT/'artifacts/protocol.json')['final_layout_seeds']:
            jp=folder/f'seed_{seed}.json';rp=folder/f'seed_{seed}.npz'
            if jp.exists():
                c=read(jp);assert rp.exists() and c['checkpoint_sha256']==entry['checkpoint_sha256'];rows.append(c['summary']);continue
            assert not rp.exists(),'Uncommitted raw output requires explicit review'
            lp=ROOT/'layouts/final'/f'seed_{seed}.json'
            if not lp.exists():save(lp,env.make_layout(seed,True))
            case,pre,post=rollout(actor,env,seed,read(lp));case.update(checkpoint_sha256=entry['checkpoint_sha256'],layout_sha256=sha(lp),protocol_sha256=sha(ROOT/'artifacts/protocol.json'))
            temp=rp.with_suffix('.tmp.npz');np.savez_compressed(temp,images_pre=pre,images_post=post);temp.replace(rp);save(jp,case)
            rows.append(case['summary']);p=dict(label=label,completed=len(rows),total=50,last_seed=seed,updated_beijing=beijing(),physical_gpu=2)
            save(folder/'progress.json',p);print(p,flush=True)
        save(folder/'summary.json',dict(n=len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='seed'}))
        save(folder/'complete.json',dict(status='complete',label=label,n=50,checkpoint_sha256=entry['checkpoint_sha256']))
    finally:env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--label',required=True);evaluate(p.parse_args().label)
