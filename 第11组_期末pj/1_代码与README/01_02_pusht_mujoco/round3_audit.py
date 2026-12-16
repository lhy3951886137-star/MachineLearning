"""Real action replay compares cached observations against live observations."""
import csv,json,time
import numpy as np
from shapely.geometry import Polygon
from push_t_env import make_env,VERTICES,rotation,STEP
from round2_common import ROOT,features,velocities,save_json
from round3_data import R3,History,context_sequence,geometry,load_groups

OLD_NAMES=['ee_x','ee_y','T_x','T_y','sin_T','cos_T','goal_x','goal_y','sin_goal','cos_goal','goal_minus_T_x','goal_minus_T_y','cos_delta','sin_delta','local_ee_x','local_ee_y','T_vx','T_vy','T_omega','ee_vx','ee_vy']

def check_one(env,path,cache=None):
    with np.load(path) as d:data={k:d[k].copy() for k in d.files if k!='images'}
    raw=data['states'];actions=data['actions'];seed=int(data['seed'])
    if cache:
        with np.load(cache) as d:offline_velocity=d['velocities'].copy()
    else:offline_velocity=data['velocities']
    prefix=data.get('prefix_states',np.empty((0,10),np.float32));prefix_actions=data.get('prefix_actions',np.empty((0,2),np.float32))
    offline=features(raw,offline_velocity)
    sequence=dict(states=raw,actions=actions,prior_states=prefix[-2:],prior_action=prefix_actions[-1] if len(prefix_actions) else np.zeros(2,np.float32))
    offline_context=context_sequence(sequence)
    mean=np.asarray(json.loads((ROOT/'runs/state_act/stats.json').read_text())['mean'])
    r2stats=json.loads((ROOT/'round2/runs/state_geometry/stats.json').read_text());std=np.asarray(r2stats['std'])
    env.reset_task(seed);history=History();previous=None
    for a in prefix_actions:
        now=env.state_vector();history.observe(now);history.executed(a);previous=now.copy();env.move(a)
    errors=[];context_errors=[];analytic_errors=[];rows=[]
    for t,(off,a) in enumerate(zip(offline,actions)):
        now=env.state_vector();live=features(now,velocities(now,previous));ctx=history.observe(now)
        errors.append(abs(live-off));context_errors.append(abs(ctx-offline_context[t]))
        theta=float(np.arctan2(now[4],now[5]));goal_theta=float(np.arctan2(now[8],now[9]))
        independent_local=rotation(theta).T@(now[:2]-now[2:4])
        analytic_errors.append(float(np.max(abs(live[14:16]-independent_local))))
        assert np.allclose(live[12:14],[np.cos(goal_theta-theta),np.sin(goal_theta-theta)],atol=1e-6)
        if t in [0,1,2,len(actions)-1]:rows.append(dict(t=t,offline=off.tolist(),online=live.tolist(),absolute_error=errors[-1].tolist()))
        previous=now.copy();history.executed(a);env.move(a)
    err=np.asarray(errors);ctxerr=np.asarray(context_errors)
    result=dict(file=str(path),seed=seed,frames=len(raw),dt=.05,per_dimension_max_abs_error=dict(zip(OLD_NAMES,err.max(0).tolist())),max_normalized_error=float((err/std).max()),max_history_context_error=float(ctxerr.max()),independent_local_rotation_error=max(analytic_errors),selected_frames=rows,passed=bool(err.max()<1e-4 and (err/std).max()<.01 and ctxerr.max()<1e-5))
    return result

def coverage(r):
    p=Polygon(VERTICES@rotation(float(np.arctan2(r[4],r[5]))).T+r[2:4])
    q=Polygon(VERTICES@rotation(float(np.arctan2(r[8],r[9]))).T+r[6:8])
    return p.intersection(q).area/q.area

def style_audit():
    groups=load_groups(True);bins=[(0,.75),(.75,.9),(.9,.95),(.95,1.0001)];result={}
    for name in ['base','recovery']:
        episodes=groups[name+'_train']+groups[name+'_validation'];rows=[]
        for e in episodes:
            cov=np.array([coverage(s) for s in e['states']]);a=e['actions']
            rows.extend(zip(cov,np.linalg.norm(a,axis=1),np.linalg.norm(np.diff(a,axis=0,prepend=a[:1]),axis=1)))
        rows=np.asarray(rows)
        result[name]=dict(episodes=len(episodes),frames=len(rows),coverage_bins=[])
        for low,high in bins:
            rr=rows[(rows[:,0]>=low)&(rows[:,0]<high)]
            result[name]['coverage_bins'].append(dict(low=low,high=high,frames=len(rr),mean_action_norm=float(rr[:,1].mean()) if len(rr) else None,mean_action_change=float(rr[:,2].mean()) if len(rr) else None))
    result.update(control_freq=20,max_xy_increment_m=STEP,recovery_suffix_cap_steps=160,recovery_sampling_probability=.2,interpretation='Same OSC wrapper and step scale. Recovery expert deliberately halves pushing actions above 85% coverage; action style is not identical. Labels stay unscaled actual executed actions.')
    save_json(R3/'audit/action_style.json',result);return result

def run():
    out=R3/'audit';out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return json.loads((out/'complete.json').read_text())
    env=make_env(False)
    try:
        results=[check_one(env,ROOT/'data/episode_0000.npz',ROOT/'round2/base/episode_0000.npz'),check_one(env,ROOT/'round2/recovery/episode_0000.npz')]
    finally:env.close()
    for r in results:
        print(json.dumps({k:v for k,v in r.items() if k!='selected_frames'}),flush=True)
    save_json(out/'feature_replay.json',results)
    with (out/'feature_dimension_errors.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['file','dimension','max_absolute_error'])
        for r in results:
            for name,err in r['per_dimension_max_abs_error'].items():writer.writerow([r['file'],name,err])
    if not all(r['passed'] for r in results):raise RuntimeError('Offline/live feature audit failed; training is blocked until fixed')
    style_audit();result=dict(passed=True,replay_files=2,max_feature_error=max(max(r['per_dimension_max_abs_error'].values()) for r in results),max_history_context_error=max(r['max_history_context_error'] for r in results))
    save_json(out/'complete.json',result);return result

if __name__=='__main__':run()
