"""Disjoint native validation or the previously frozen 100 obstacle test cases."""
import argparse
import csv
import importlib.util
from pathlib import Path
import json
import sys
import time

from rnr_core import ROOT,FROZEN,BASE,RNRPolicy,sha,dump
import numpy as np
import torch


def harness():
    spec=importlib.util.spec_from_file_location('frozen_evaluation_harness',FROZEN/'evaluate_frozen.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Retain the existing functions and source, directing artifacts to this run.
    module.ROOT=ROOT
    module.init_runtime();module.register_environment()
    return module


@torch.inference_mode()
def native_validation(module,policy,checkpoint,output):
    config=policy.config;seeds=config['validation_seeds'];all_rows=[]
    before=module.frozen_hash(policy.models)
    for start in range(0,len(seeds),10):
        batch=seeds[start:start+10]
        env=module.make_environment(len(batch),native=True);u=env.unwrapped
        try:
            torch.manual_seed(771116000+start//10)
            obs,info=u.reset(seed=batch,options={'reconfigure':True})
            assert obs.shape==(len(batch),31)
            policy.reset(len(batch),200)
            active=~info['success'].clone();success=info['success'].clone()
            lengths=np.zeros(len(batch),dtype=int)
            maximum=u.pseudo_render_intersection().clone()
            for step in range(200):
                if not active.any():break
                action,_=policy.action(obs,step);action=action.clamp(-1,1).clone();action[~active]=0
                obs,_,_,_,info=u.step(action)
                coverage=u.pseudo_render_intersection()
                maximum=torch.maximum(maximum,torch.where(active,coverage,maximum))
                done=active&(info['success']|(step==199))
                success[done]=info['success'][done];lengths[done.cpu().numpy()]=step+1
                active&=~done
            for i,seed in enumerate(batch):
                all_rows.append(dict(seed=seed,success=int(success[i]),steps=int(lengths[i]),maximum_coverage=float(maximum[i])))
        finally:env.close()
    after=module.frozen_hash(policy.models);assert before==after
    result={'status':'complete','kind':'native_validation_not_obstacle_test',
            'checkpoint_sha256':sha(checkpoint),'iteration':policy.identities['iteration'],
            'episodes':len(all_rows),'successes':sum(x['success'] for x in all_rows),
            'success_rate':sum(x['success'] for x in all_rows)/len(all_rows),
            'mean_maximum_coverage':float(np.mean([x['maximum_coverage'] for x in all_rows])),
            'optimizer_updates':0,'fingerprints':{'before':before,'after':after},'rows':all_rows}
    dump(output,result);return result


@torch.inference_mode()
def final_test(module,policy,checkpoint):
    output=ROOT/'results';output.mkdir(exist_ok=True)
    if (output/'protocol.json').exists():raise RuntimeError('Preserve existing final test; no overwrite')
    previous=json.loads((FROZEN/'results/protocol.json').read_text())
    training=json.loads((ROOT/'training_summary.json').read_text())
    assert training['status']=='complete'
    seeds=previous['seeds'];assert not set(seeds)&set(policy.config['validation_seeds'])
    protocol={**{key:previous[key] for key in ['seeds','batch_size','max_controls','control_mode',
        'physical_gpu','obstacle_count','cube_edge_m','success','collision_impulse_threshold_Ns',
        'policy_observation','full_diagnostic_state_dimension']},
        'policy_label':policy.label,'checkpoint':policy.identities,'optimizer_updates_during_test':0,
        'training_source':'official released 714 demonstrations; random initialization',
        'training_updates':training['iterations'],'checkpoint_selection':'native validation only',
        'base_evaluation_protocol_sha256':sha(FROZEN/'results/protocol.json'),
        'source_sha256':{str(p):sha(p) for p in [ROOT/'evaluate_rnrdp.py',ROOT/'rnr_core.py',
            FROZEN/'evaluate_frozen.py',BASE/'common.py',BASE/'obstacle_env.py']},
        'limitations':['31D native state does not include obstacle coordinates',
            'single locally trained seed, not author-released checkpoint or full multi-seed paper reproduction',
            'training data and budgets differ from other public checkpoint families',
            'selected_c in shared trace format is not applicable to RNR-DP (stored as zero)']}
    dump(output/'protocol.json',protocol)
    before=module.frozen_hash(policy.models);rows=[];batch_stats=[]
    for index,start in enumerate(range(0,100,10)):
        group,stats=module.rollout_batch(policy,seeds[start:start+10],200,index,output)
        for row in group:
            old=json.loads((FROZEN/f'results/RAIN_original/seed_{row["seed"]}.json').read_text())
            assert row['initial_state_sha256']==old['initial_state_sha256']
        rows.extend(group);batch_stats.append(stats)
        dump(output/'status.json',{'status':'running','completed_episodes':len(rows),'optimizer_updates':0})
        print(json.dumps({'final_episodes':len(rows),'successes':sum(x['success'] for x in rows),
                          'collisions':sum(x['collision'] for x in rows)}),flush=True)
    after=module.frozen_hash(policy.models);assert before==after
    n=len(rows);success=sum(x['success'] for x in rows);hits=sum(x['collision'] for x in rows)
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with (output/'episodes.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    result={'status':'complete','policy':policy.label,'episodes':n,'successes':success,'success_rate':success/n,
            'success_wilson95':module.wilson(success,n),'collision_rate':hits/n,
            'timeout_rate':sum(x['timeout'] for x in rows)/n,
            'mean_maximum_coverage':float(np.mean([x['maximum_coverage'] for x in rows])),
            'mean_final_coverage':float(np.mean([x['final_coverage'] for x in rows])),
            'fingerprints':{'before':before,'after':after},'optimizer_updates_during_test':0,
            'paired_initial_states_equal_to_previous_100_layouts':True,'batch_statistics':batch_stats,
            'checkpoint_sha256':sha(checkpoint),'training_iterations':training['iterations'],
            'selected_checkpoint_iteration':policy.identities['iteration'],
            'protocol_sha256':sha(output/'protocol.json')}
    dump(output/'summary.json',result);dump(output/'status.json',{'status':'complete','completed_episodes':100})
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--native-validation',action='store_true');parser.add_argument('--output')
    args=parser.parse_args();module=harness();checkpoint=Path(args.checkpoint)
    policy=RNRPolicy(checkpoint)
    result=native_validation(module,policy,checkpoint,Path(args.output)) if args.native_validation else final_test(module,policy,checkpoint)
    print(json.dumps({key:value for key,value in result.items() if key not in ('rows','batch_statistics')}),flush=True)


if __name__=='__main__':main()
