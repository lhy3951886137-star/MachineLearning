"""Same diffusion network, versioned physics and fully declared normalization."""
import json,math
from collections import deque
from pathlib import Path
import numpy as np
import torch
from round2_common import ROOT,save_json,atomic_npz
from round3_data import History
from round3_models import StateDiffusion

def model(cfg):
    m=StateDiffusion(20,.1)
    if cfg['normalization']=='MIN_MAX':m.sampling_scheduler.register_to_config(clip_sample=True,clip_sample_range=1.)
    return m

class Policy:
    def __init__(self,path,execution=8):
        ck=torch.load(path,map_location='cpu',weights_only=False);self.cfg=ck['config'];self.stats=ck['stats'];self.model=model(self.cfg).cuda().eval();self.model.load_state_dict(ck['ema']);self.execution=execution;self.history=History(2,False)
    def reset(self,seed):
        self.history.reset();self.queue=deque();self.generator=torch.Generator(device='cuda').manual_seed(seed+314159)
    @torch.inference_mode()
    def action(self,raw):
        f=self.history.observe(raw)
        if not self.queue:
            s=(f-np.asarray(self.stats['state_center'],np.float32))/np.asarray(self.stats['state_scale'],np.float32)
            pred=self.model.sample(torch.tensor(s,device='cuda')[None],self.generator)[0].cpu().numpy()
            a=pred*np.asarray(self.stats['action_scale'],np.float32)+np.asarray(self.stats['action_center'],np.float32)
            if not np.isfinite(a).all():raise RuntimeError('Nonfinite policy command')
            self.queue.extend(a[:self.execution])
        return np.clip(self.queue.popleft(),-1,1).astype(np.float32)

def evaluate(policy,seeds,out):
    from push_t_env import make_env as old_env
    from precision_env import make_env as precise_env
    old=policy.cfg['dataset']=='original';env=(old_env if old else precise_env)(False)
    horizon=600 if old else 2000;out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    try:
        for seed in seeds:
            file=out/f'seed_{seed}.json'
            if file.exists():row=json.loads(file.read_text())
            else:
                env.reset_task(seed);policy.reset(seed);metrics=[];states=[];actions=[]
                for _ in range(horizon):
                    if (ROOT/'STOP_REQUESTED').exists():raise InterruptedError('Stop requested')
                    raw=env.state_vector();a=policy.action(raw);states.append(raw);actions.append(a);env.move(a);m=env.metrics();metrics.append([m[k] for k in ['coverage','iou','distance','angle','z','tilt']])
                    if m['coverage']>=.95 or m['tilt']>.2 or m['z']<.79 or abs(env.xy()).max()>.35:break
                mm=np.asarray(metrics);idx=int(mm[:,0].argmax());peak=mm[idx]
                row=dict(seed=seed,success=bool(peak[0]>=.95 and mm[:,5].max()<.2),max_coverage=float(peak[0]),final_coverage=float(mm[-1,0]),distance_at_max_mm=float(peak[2]*1000),angle_at_max_deg=float(np.degrees(peak[3])),steps=len(actions))
                atomic_npz(out/f'trace_{seed}.npz',states=np.asarray(states),actions=np.asarray(actions),metrics=mm);save_json(file,row)
            rows.append(row);save_json(out/'progress.json',dict(completed=len(rows),target=len(seeds),last=row))
    finally:env.close()
    failed=[r for r in rows if not r['success']];p=float(np.mean([r['success'] for r in rows]));n=len(rows);z=1.96;c=(p+z*z/2/n)/(1+z*z/n);margin=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n)
    result=dict(success_rate=p,successes=sum(r['success'] for r in rows),n=n,success_ci95=[c-margin,c+margin],mean_max_coverage=float(np.mean([r['max_coverage'] for r in rows])),failed_distance_at_max_mm=float(np.mean([r['distance_at_max_mm'] for r in failed])) if failed else None,failed_angle_at_max_deg=float(np.mean([r['angle_at_max_deg'] for r in failed])) if failed else None,episodes=rows)
    save_json(out/'summary.json',result);return result
