"""DAgger-style expert takeover; noisy learner actions are never BC labels."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from collect import Expert
from push_t_env import make_env,rotation
from round2_common import ROOT,R2,Policy,velocities,atomic_npz,save_json

class PrecisionExpert(Expert):
    def action(self,env):
        action=super().action(env)
        if self.stage=='push':
            p,a=env.pose();normal=rotation(a)@self.normal;contact=p[:2]+rotation(a)@self.contact
            gap=float((contact-env.xy())@normal)
            if gap>.010:self.remaining=max(self.remaining,10)
            elif env.metrics()['coverage']>.85:action=action*.5
        return action

def attempt(env,policy,seed):
    env.reset_task(seed);policy.reset();rng=np.random.default_rng(seed)
    prefix=[];prefix_states=[];coverages=[];takeover='timeout'
    for t in range(300):
        if (ROOT/'STOP_REQUESTED').exists():raise InterruptedError('Stop requested')
        raw=env.state_vector();action=policy.action(raw)
        if rng.random()<.15:action=np.clip(action+rng.normal(0,.15,2),-1,1)
        # Quantize before execution, so the recorded command is the exact
        # command MuJoCo receives, including noisy learner prefixes.
        action=np.asarray(action,dtype=np.float32)
        prefix.append(action.copy());prefix_states.append(raw);env.move(action);m=env.metrics();coverages.append(m['coverage'])
        if m['tilt']>.2 or m['z']<.79 or np.max(np.abs(env.xy()))>.35:return None,dict(seed=seed,accepted=False,reason='unsafe_learner_state')
        if m['coverage']>=.95:takeover='precision_finish';break
        if max(coverages)>=.75 and max(coverages)-coverages[-1]>.07:takeover='overshoot';break
        if t>=100 and m['coverage']>=.70 and np.ptp(coverages[-30:])<.003:takeover='near_goal_stall';break
    initial=env.sim.data.qpos.copy();initial_v=env.sim.data.qvel.copy();initial_cov=env.metrics()['coverage']
    previous=prefix_states[-1];expert=PrecisionExpert();states=[];vv=[];actions=[];metrics=[];holds=0
    for t in range(1000):
        if (ROOT/'STOP_REQUESTED').exists():raise InterruptedError('Stop requested')
        m=env.metrics();raw=env.state_vector()
        if m['coverage']>=.97:
            if holds==3:break
            action=np.zeros(2);holds+=1
        else:action=expert.action(env);holds=0
        action=np.asarray(action,dtype=np.float32)
        states.append(raw);vv.append(velocities(raw,previous));previous=raw.copy();actions.append(action.copy())
        env.move(action);m=env.metrics();metrics.append([m[k] for k in ['coverage','iou','distance','angle','z','tilt']])
        if m['tilt']>.2 or m['z']<.79 or np.max(np.abs(env.xy()))>.35:break
    accepted=bool(len(actions)>0 and holds==3 and env.metrics()['coverage']>=.97 and max(m[5] for m in metrics)<.2)
    row=dict(seed=seed,accepted=accepted,takeover=takeover,takeover_coverage=initial_cov,final_coverage=env.metrics()['coverage'],max_coverage=max(m[0] for m in metrics),learner_steps=len(prefix),expert_steps=len(actions))
    data=dict(seed=np.int64(seed),states=np.asarray(states,np.float32),velocities=np.asarray(vv,np.float32),actions=np.asarray(actions,np.float32),prefix_actions=np.asarray(prefix,np.float32),prefix_states=np.asarray(prefix_states,np.float32),metrics=np.asarray(metrics),takeover_qpos=initial,takeover_qvel=initial_v,goal=env.goal.copy(),fixed_orientation=env.fixed_orientation.copy())
    return data,row

def replay(env,data):
    env.reset_task(int(data['seed']));maximum=0.;prefix_error=0.
    for raw,action in zip(data['prefix_states'],data['prefix_actions']):
        prefix_error=max(prefix_error,float(np.max(np.abs(env.state_vector()-raw))));env.move(action)
    maximum=prefix_error
    for raw,action in zip(data['states'],data['actions']):
        maximum=max(maximum,float(np.max(np.abs(env.state_vector()-raw))));env.move(action)
    return dict(seed=int(data['seed']),prefix_error=prefix_error,max_state_error=maximum,final_coverage=env.metrics()['coverage'],success=bool(maximum<1e-5 and env.metrics()['coverage']>=.97))

def collect(path,target=75,max_attempts=150):
    torch.set_num_threads(4);out=R2/'recovery';out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return json.loads((out/'complete.json').read_text())
    policy=Policy(path,1);env=make_env(False);started=time.monotonic()
    rows=[]
    if (out/'attempts.jsonl').exists():rows=[json.loads(x) for x in (out/'attempts.jsonl').read_text().splitlines() if x.strip()]
    accepted=len(list(out.glob('episode_*.npz')))
    checks=json.loads((out/'replay_audit.json').read_text()) if (out/'replay_audit.json').exists() else []
    try:
        for index in range(len(rows),max_attempts):
            if accepted>=target:break
            seed=1000000+index
            data,row=attempt(env,policy,seed)
            row.update(seconds=time.monotonic()-started,accepted_total=accepted)
            if row['accepted']:
                if accepted<5:
                    check=replay(env,data);checks.append(check);save_json(out/'replay_audit.json',checks)
                    if not check['success']:raise RuntimeError(f'Recovery replay failed: {check}')
                atomic_npz(out/f'episode_{accepted:04d}.npz',**data);accepted+=1
            with (out/'attempts.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            rows.append(row)
            save_json(out/'status.json',dict(status='collecting',accepted=accepted,target=target,attempts=index+1,max_attempts=max_attempts,last=row))
            print(json.dumps(row),flush=True)
    except InterruptedError:
        save_json(out/'status.json',dict(status='stopped',accepted=accepted,target=target,attempts=len(rows)));return None
    finally:env.close()
    if accepted<50:raise RuntimeError(f'Only {accepted} precision recoveries in {max_attempts} attempts; minimum 50 required. No failed snippets were accepted.')
    paths=sorted(out.glob('episode_*.npz'));order=np.random.default_rng(20261125).permutation(len(paths));val=set(order[:max(5,len(paths)//5)].tolist());episodes=[]
    for i,p in enumerate(paths):
        with np.load(p) as d:seed=int(d['seed']);frames=len(d['actions'])
        assert seed not in range(900000,900050) and seed not in range(920000,920050)
        episodes.append(dict(file=p.name,seed=seed,frames=frames,partition='validation' if i in val else 'train',sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    result=dict(episodes=episodes,accepted=accepted,requested=target,attempts=len(rows),terminal_coverage=.97,terminal_hold_steps=3,replays=checks,learner_checkpoint=str(path),learner_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),label_rule='Only clean expert takeover actions; learner and perturbed actions excluded from training labels')
    save_json(out/'complete.json',result);save_json(out/'status.json',dict(status='complete',accepted=accepted,target=target,attempts=len(rows)))
    return result

if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--policy',default=str(R2/'runs/state_geometry/best.pt'));p.add_argument('--target',type=int,default=75);p.add_argument('--max-attempts',type=int,default=150);p.add_argument('--probe',action='store_true');a=p.parse_args()
    if a.probe:
        policy=Policy(a.policy,1);env=make_env(False)
        for seed in [1100000,1100001,1100002]:
            data,row=attempt(env,policy,seed)
            if row['accepted']:row['replay']=replay(env,data)
            print(json.dumps(row),flush=True)
        env.close()
    else:collect(a.policy,a.target,a.max_attempts)
