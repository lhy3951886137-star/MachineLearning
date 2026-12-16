"""Independently audit downloaded raw paired traces and the declared fixed adapter."""
from pathlib import Path
import csv
import json
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
LABELS=['official_PPO_original','nonofficial_ACT_original']

def main():
    rows=[];paired_initial={};adapter_error=0.;input_error=0.;reversal_changes=[]
    for label in LABELS:
        for seed in range(2390000,2390100):
            p=ROOT/f'direct_evaluation/{label}/seed_{seed}';meta=json.loads(p.with_suffix('.json').read_text(encoding='utf-8'))
            with np.load(p.with_suffix('.npz')) as z:
                pre=z['state_pre'];post=z['state_post'];commands=z['action']
                assert len(pre)==len(post)==meta['summary']['steps']
                assert np.array_equal(pre[1:],post[:-1])
                assert np.array_equal(z['physics_pre'][1:],z['physics_post'][:-1])
                assert len(z['images'])==len(pre)+1
                initial=(np.asarray(meta['initial_observation']),np.asarray(meta['initial_physics']),z['initial_front_rgb'],z['initial_wrist_rgb'],z['images'][0])
                if seed in paired_initial:assert all(np.array_equal(a,b) for a,b in zip(paired_initial[seed],initial))
                else:paired_initial[seed]=initial
                tcp=np.vstack([pre[:1,14:17],post[:,14:17]]);motion=np.diff(tcp,axis=0);norm=np.linalg.norm(motion,axis=1)
                if len(motion)>1:
                    cosine=(motion[:-1]*motion[1:]).sum(1)/(norm[:-1]*norm[1:]).clip(1e-12)
                    reverse=(cosine<-.5)&(norm[:-1]>1e-4)&(norm[1:]>1e-4)
                else:reverse=np.zeros(0,bool)
                full=int(reverse.sum());original=int(reverse[:-1].sum()) if len(reverse) else 0
                if full!=original:reversal_changes.append(dict(label=label,seed=seed,old=original,including_last_control=full))
                tee=np.vstack([pre[:1,24:27],post[:,24:27]]);td=np.linalg.norm(tee[:,:2]-tee[:1,:2],axis=1)
                row=dict(label=label,seed=seed,success=meta['summary']['success'],collision=meta['summary']['collision'],timeout=meta['summary']['timeout'],
                    steps=len(pre),T_max_planar_displacement_m=float(td.max()),tcp_path_m=float(norm.sum()),
                    reversals_all_actual_controls=full,reversals_pre_control_positions=original)
                if label=='nonofficial_ACT_original':
                    expected_steps=np.arange(0,len(pre),50);assert np.array_equal(z['policy_decision_steps'],expected_steps)
                    physical=z['physics_pre']
                    # Schema: sorted actors, then7-DoF articulation state
                    # [root pose7, root velocities6, qpos7, qvel7]. Use the
                    # recorded root pose, including GPU-origin float rounding.
                    assert np.array_equal(physical[:,-14:-7],pre[:,:7])
                    assert np.array_equal(physical[:,-7:],pre[:,7:14])
                    base_xy=physical[:,-27:-25]
                    expected_state=pre[expected_steps,14:16]-base_xy[expected_steps]
                    ie=float(np.abs(expected_state-z['policy_source_state']).max());input_error=max(input_error,ie);assert ie<=1e-6
                    target=np.column_stack([z['source_absolute_action_xy']+base_xy,np.full(len(pre),.024,np.float32)])
                    expected_command=((target-pre[:,14:17])/.1).clip(-1,1)
                    ae=float(np.abs(expected_command-commands).max());adapter_error=max(adapter_error,ae);assert ae<=1e-5
                    assert np.array_equal(z['policy_front_rgb'][0],z['initial_front_rgb']) and np.array_equal(z['policy_wrist_rgb'][0],z['initial_wrist_rgb'])
                    row['model_forward_calls']=len(expected_steps)
                else:row['model_forward_calls']=len(pre)
                rows.append(row)
                if seed==2390000:
                    folder=ROOT/'direct_evaluation/inspection';folder.mkdir(exist_ok=True)
                    Image.fromarray(z['images'][0]).save(folder/f'{label}_first.png')
                    Image.fromarray(z['images'][-1]).save(folder/f'{label}_last.png')
    aggregate={}
    for label in LABELS:
        subset=[r for r in rows if r['label']==label]
        aggregate[label]=dict(n=100,success=sum(r['success'] for r in subset),collisions=sum(r['collision'] for r in subset),timeouts=sum(r['timeout'] for r in subset),
            T_moved_less_than_1cm=sum(r['T_max_planar_displacement_m']<.01 for r in subset),
            mean_T_max_planar_displacement_m=float(np.mean([r['T_max_planar_displacement_m'] for r in subset])),
            mean_reversals_including_last_control=float(np.mean([r['reversals_all_actual_controls'] for r in subset])))
    result=dict(status='PASS',raw_episodes=200,paired_full_initial_physics_state_front_wrist_review_RGB_exact=True,
        state_and_full_physics_continuity=True,ACT_FIFO50_verified=True,ACT_source_state_conversion_max_error=input_error,
        ACT_executed_command_conversion_max_error=adapter_error,optimizer_updates=0,aggregate=aggregate,
        reversal_count_last_interval_audit=dict(changed_episodes=reversal_changes,
            note='Original statistics use differences of pre-control positions; full-control counts include the final actual displacement. Main success/collision/coverage statistics are unaffected.'))
    (ROOT/'artifacts/direct_raw_result_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (ROOT/'direct_evaluation/diagnostics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(result))

if __name__=='__main__':main()
