"""Causal deployment history and metrics at maximum coverage, in physical units."""
import json,math
from collections import deque
from pathlib import Path
import numpy as np
import torch
from round2_common import ROOT,features as old_features,velocities,save_json,atomic_npz,Policy as OldPolicy
from round3_data import History,R3
from round3_models import build,act_forward

class Policy:
    vision=False
    def __init__(self,path,steps=None,weight_kind='ema'):
        ck=torch.load(path,map_location='cpu',weights_only=False);self.cfg=ck['config'];self.stats=ck['stats']
        self.model=build(self.cfg).cuda().eval()
        self.model.load_state_dict(ck['ema'] if weight_kind=='ema' and 'ema' in ck else ck['model'])
        self.steps=steps or self.cfg['n_action_steps'];self.weight_kind=weight_kind
        self.mean=np.asarray(self.stats['mean'],np.float32);self.std=np.asarray(self.stats['std'],np.float32)
        self.am=np.asarray(self.stats['action_mean'],np.float32);self.astd=np.asarray(self.stats['action_std'],np.float32)
        self.history=History(self.cfg['history'],self.cfg['previous_action']);self.reset()
    def reset(self,seed=0):
        self.history.reset();self.previous=None;self.queue=deque()
        self.generator=torch.Generator(device='cuda').manual_seed(int(seed)+314159)
    @torch.inference_mode()
    def action(self,raw):
        f=self.history.observe(raw)
        if self.cfg['feature_mode']=='r2':f=old_features(raw,velocities(raw,self.previous))
        elif self.cfg['feature_mode']=='clean_padded':f=np.r_[f,np.zeros(11,np.float32)]
        self.previous=raw.copy()
        if not self.queue:
            state=torch.tensor((f-self.mean)/self.std,dtype=torch.float32,device='cuda')[None]
            if self.cfg['algorithm']=='diffusion':plan=self.model.sample(state,self.generator)[0].cpu().numpy()
            else:
                with torch.autocast('cuda',dtype=torch.bfloat16):plan=act_forward(self.model,self.cfg,state)[0][0].float().cpu().numpy()
            if not np.isfinite(plan).all():raise RuntimeError('Nonfinite deployment action')
            self.queue.extend((plan*self.astd+self.am)[:self.steps])
        action=np.clip(self.queue.popleft(),-1,1).astype(np.float32)
        self.history.executed(action)
        return action

class LegacyPolicy:
    vision=False
    def __init__(self,path,steps):self.inner=OldPolicy(path,steps)
    def reset(self,seed=0):self.inner.reset()
    def action(self,raw):return self.inner.action(raw)

def rollout(env,policy,seed,path=None):
    env.reset_task(seed);policy.reset(seed);states=[];actions=[];metrics=[]
    for _ in range(600):
        if (ROOT/'STOP_REQUESTED').exists():raise InterruptedError('Stop requested')
        raw=env.state_vector();a=policy.action(raw)
        states.append(raw);actions.append(a);env.move(a);m=env.metrics()
        metrics.append([m[k] for k in ['coverage','iou','distance','angle','z','tilt']])
        if m['coverage']>=.95 or m['tilt']>.2 or m['z']<.79 or abs(env.xy()).max()>.35:break
    mm=np.asarray(metrics);idx=int(mm[:,0].argmax());best=mm[idx]
    if path:atomic_npz(path,seed=np.int64(seed),states=np.asarray(states),actions=np.asarray(actions),metrics=mm)
    success=bool(best[0]>=.95 and mm[:,5].max()<.2)
    if success:reason='success'
    elif best[0]>=.9 and best[0]-mm[-1,0]>.05:reason='overshoot'
    elif best[2]<.005 and best[3]>.08:reason='angular_alignment'
    elif np.linalg.norm(np.diff(np.asarray(states)[-80:,:2],axis=0),axis=1).sum()<.01:reason='stalled'
    else:reason='translation_or_reposition'
    return dict(seed=int(seed),success=success,max_coverage=float(best[0]),final_coverage=float(mm[-1,0]),max_coverage_step=idx+1,distance_at_max_mm=float(best[2]*1000),angle_at_max_deg=float(np.degrees(best[3])),final_distance_mm=float(mm[-1,2]*1000),final_angle_deg=float(np.degrees(mm[-1,3])),steps=len(actions),failure_type=reason)

def evaluate(policy,seeds,out,trace_failures=True):
    from push_t_env import make_env
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[];env=make_env(False)
    # Completed per-seed results allow read-only resumption of interrupted eval.
    try:
        for seed in seeds:
            done=out/f'seed_{seed}.json'
            if done.exists():row=json.loads(done.read_text())
            else:
                trace=out/f'trace_{seed}.npz' if trace_failures else None
                row=rollout(env,policy,seed,trace);save_json(done,row)
            rows.append(row);save_json(out/'progress.json',dict(completed=len(rows),target=len(seeds),last=row))
    finally:env.close()
    p=float(np.mean([r['success'] for r in rows]));n=len(rows);z=1.96
    c=(p+z*z/2/n)/(1+z*z/n);m=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n)
    failed=[r for r in rows if not r['success']]
    result=dict(success_rate=p,successes=sum(r['success'] for r in rows),n=n,success_ci95=[c-m,c+m],mean_max_coverage=float(np.mean([r['max_coverage'] for r in rows])),mean_distance_at_max_mm=float(np.mean([r['distance_at_max_mm'] for r in rows])),mean_angle_at_max_deg=float(np.mean([r['angle_at_max_deg'] for r in rows])),failed_mean_distance_at_max_mm=float(np.mean([r['distance_at_max_mm'] for r in failed])) if failed else None,failed_mean_angle_at_max_deg=float(np.mean([r['angle_at_max_deg'] for r in failed])) if failed else None,episodes=rows)
    save_json(out/'summary.json',result);return result

def baseline():
    out=R3/'baseline';summary={}
    for name,path,steps in [('run1',ROOT/'runs/state_act/best.pt',2),('run2',ROOT/'round2/runs/state_geometry/best.pt',1)]:
        file=out/name/'summary.json'
        if file.exists():result=json.loads(file.read_text())
        else:result=evaluate(LegacyPolicy(path,steps),list(range(900000,900050)),out/name)
        summary[name]={k:v for k,v in result.items() if k!='episodes'}
        save_json(out/'comparison.json',summary)
        print(json.dumps(dict(baseline=name,**summary[name])),flush=True)
    return summary
