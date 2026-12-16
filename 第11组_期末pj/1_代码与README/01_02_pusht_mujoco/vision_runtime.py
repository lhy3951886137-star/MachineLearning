"""Pure image + robot XY online policy and disjoint-seed evaluation."""
from collections import deque
import math,os
from pathlib import Path
import numpy as np
import torch
from vision_io import S2,save_json,read_json,stopped
from vision_data import npz
from vision_env import make_env,observe
from vision_model import VisionDiffusion

class Policy:
    def __init__(self,path=None,net=None,stats=None):
        if net is None:
            ck=torch.load(path,map_location='cpu',weights_only=False)
            net=VisionDiffusion().cuda().eval();net.load_state_dict(ck['ema']);stats=ck['stats']
        self.net=net.eval();self.stats=stats
    def reset(self,seed):
        self.history=deque(maxlen=2);self.queue=deque();self.generator=torch.Generator(device='cuda').manual_seed(seed+314159)
    @torch.inference_mode()
    def action(self,observation):
        # No access to env, raw state, object pose or target coordinates here.
        assert set(observation)=={'robot_xy','images'} and observation['robot_xy'].shape==(2,)
        self.history.append(observation)
        if len(self.history)==1:self.history.append(observation)
        if not self.queue:
            robot=np.stack([x['robot_xy'] for x in self.history]);images=np.stack([x['images'] for x in self.history])
            robot=(robot-np.asarray(self.stats['robot_center'],np.float32))/np.asarray(self.stats['robot_scale'],np.float32)
            pred=self.net.sample(torch.as_tensor(robot,device='cuda')[None],torch.as_tensor(images,device='cuda')[None],self.generator)[0].cpu().numpy()
            if not np.isfinite(pred).all():raise RuntimeError('Nonfinite vision action')
            self.queue.extend(pred[:4])
        return np.clip(self.queue.popleft(),-1,1).astype(np.float32)

def evaluate(policy,seeds,out,zero_images=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);env=make_env();rows=[]
    try:
        for seed in seeds:
            file=out/f'seed_{seed}.json'
            if file.exists():row=read_json(file)
            else:
                env.reset_task(seed);policy.reset(seed);metrics=[];actions=[];states=[]
                for t in range(2000):
                    stopped();obs=observe(env)
                    if zero_images:obs['images'][:]=0
                    a=policy.action(obs);states.append(env.state_vector());actions.append(a);env.move(a);m=env.metrics()
                    metrics.append([m[k] for k in ['coverage','iou','distance','angle','z','tilt']])
                    if m['coverage']>=.95 or m['tilt']>.2 or m['z']<.79 or abs(env.xy()).max()>.35:break
                mm=np.asarray(metrics);peak=mm[int(mm[:,0].argmax())]
                row=dict(seed=seed,success=bool(peak[0]>=.95 and mm[:,5].max()<.2),max_coverage=float(peak[0]),final_coverage=float(mm[-1,0]),distance_at_max_mm=float(peak[2]*1000),angle_at_max_deg=float(np.degrees(peak[3])),steps=len(actions))
                npz(out/f'trace_{seed}.npz',states=np.asarray(states),actions=np.asarray(actions),metrics=mm);save_json(file,row)
            rows.append(row);save_json(out/'progress.json',dict(pid=os.getpid(),completed=len(rows),target=len(seeds),last=row))
    finally:env.close()
    n=len(rows);p=sum(r['success'] for r in rows)/n;z=1.96;c=(p+z*z/2/n)/(1+z*z/n);margin=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n)
    result=dict(success_rate=p,successes=sum(r['success'] for r in rows),n=n,success_ci95=[c-margin,c+margin],mean_max_coverage=float(np.mean([r['max_coverage'] for r in rows])),episodes=rows)
    save_json(out/'summary.json',result);return result

def finish():
    import hashlib
    run=S2/'runs/vision_diffusion';checkpoint=run/'best.pt' if (run/'best.pt').exists() else (S2.parent.parent.parent/'2_模型权重/01_02_pusht_mujoco/stage2/runs/vision_diffusion/best.pt');ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    frozen=dict(checkpoint=str(checkpoint),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),step=ck['step'],n_action_steps=4,num_inference_steps=16,development_success=ck['best_key'][0])
    save_json(S2/'frozen_vision.json',frozen)
    # Confirm the selected checkpoint once, on 50 unseen scenes, even when the dev gate fails.
    policy=Policy(checkpoint)
    result=evaluate(policy,range(10200000,10200050),S2/'confirmation')
    # Diagnostic only, after model selection; do not tune on confirmation results.
    control=evaluate(policy,range(10100000,10100020),S2/'zero_image_control',zero_images=True)
    development=read_json(run/f"eval_{ck['step']:06d}/summary.json")
    paired=[r for r in development['episodes'] if r['seed']<10100020]
    save_json(S2/'image_use_ablation.json',dict(checkpoint_sha256=frozen['sha256'],n=20,seeds='first 20 development scenes',full_image_success=float(np.mean([r['success'] for r in paired])),zero_image_success=control['success_rate'],full_image_coverage=float(np.mean([r['max_coverage'] for r in paired])),zero_image_coverage=control['mean_max_coverage'],affects_model_selection=False,note='Paired pixel removal diagnostic; not an independent success-rate estimate.'))
    passed=frozen['development_success']>=.85 and result['success_rate']>=.85
    gate=dict(passed=passed,required=.85,selected=frozen,confirmation={k:v for k,v in result.items() if k!='episodes'},stage3_started=False)
    save_json(S2/'vision_gate.json',gate)
    course=read_json(S2/'curriculum_gate.json');course['stage3_allowed']=passed;save_json(S2/'curriculum_gate.json',course)
    return gate

if __name__=='__main__':finish()
