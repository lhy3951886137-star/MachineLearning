"""One continuous expert correction per failed ACT parent, with command replay audit."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','2')
os.environ.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID')
import numpy as np
import torch
from common import ROOT, read, save, init_torch, prepare_sapien, now
from env_factory import make_env
from data_rollout import load_teacher, load_student, rollout, write_case


def main():
    init_torch();prepare_sapien()
    from legacy_control import enable
    enable()
    config=read('artifacts/correction_protocol.json')
    assert not (ROOT/'data/recovery/progress.json').exists(), 'Review existing recovery evidence before a restart'
    teacher,teacher_sha=load_teacher();env=make_env(16)
    accepted={'train':[],'validation':[]};eligible={'train':0,'validation':0};qualified={'train':0,'validation':0}
    all_attempts=[];parent_records=[];maximum_error=0.0;maximum_physics_error=0.0;raw_expert_actions=0;auxiliary_expert_actions=0
    try:
        for branch in ['official','transfer']:
            label='ACT_'+branch;student,parent_sha=load_student(label)
            for split,count,start_seed in [('train',config['train_parents_per_branch'],2350000),('validation',config['validation_parents_per_branch'],2360000)]:
                for offset in range(0,count,16):
                    seeds=list(range(start_seed+offset,start_seed+offset+16))
                    parents=rollout(student,'act',env,seeds,False)
                    failed=[]
                    for meta,data in parents:
                        meta.update(parent_id=f'{label}/{split}/{meta["summary"]["seed"]}',parent_policy_sha256=parent_sha,split=split)
                        parent_records.append(write_case(f'data/recovery/parents/{label}/{split}',f'seed_{meta["summary"]["seed"]}',meta,data))
                        failed.append(not bool(meta['summary']['success']))
                    chosen_prefix=[(40 if len(data['action'])>40 else 0) if fail else -1 for fail,(_,data) in zip(failed,parents)]
                    for prefix in [0,40]:
                        selected=[v==prefix for v in chosen_prefix]
                        if not any(selected):
                            continue
                        if prefix:
                            commands=np.zeros((prefix,16,3),np.float32)
                            for i,(_,data) in enumerate(parents):
                                n=min(prefix,len(data['action']));commands[:n,i]=data['action'][:n]
                        else:
                            commands=None
                        # Entire original batch and actual ACT commands are replayed. Only selected failing slots supply training data.
                        experts=rollout(teacher,'ppo',env,seeds,record_images=(len(accepted['train'])<3 and split=='train'),prefix_actions=commands,prefix_length=prefix)
                        for i,(meta,data) in enumerate(experts):
                            is_candidate=selected[i]
                            source_meta,source_data=parents[i]
                            if is_candidate:
                                error=float(np.abs(np.asarray(meta['prefix_observation'])-source_data['state_pre'][prefix]).max())
                                maximum_error=max(maximum_error,error)
                                assert error<=config['maximum_replay_state_error'], 'Original ACT-prefix replay failed; no labels may be admitted'
                                physical_error=float(np.abs(np.asarray(meta['prefix_physics'])-source_data['physics_pre'][prefix]).max())
                                maximum_physics_error=max(maximum_physics_error,physical_error)
                                assert physical_error<=config['maximum_replay_physics_error'], 'Physical pose/velocity replay audit failed'
                                assert np.array_equal(np.asarray(meta['initial_observation'],np.float32),np.asarray(source_meta['initial_observation'],np.float32))
                                assert np.array_equal(np.asarray(meta['initial_physics'],np.float32),np.asarray(source_meta['initial_physics'],np.float32))
                                eligible[split]+=1;raw_expert_actions+=len(data['action'])
                            else:
                                error=None;physical_error=None;auxiliary_expert_actions+=len(data['action'])
                            use=is_candidate and bool(meta['summary']['success']) and not meta['summary']['collision']
                            qualified[split]+=int(use)
                            meta.update(parent_id=source_meta['parent_id'] if is_candidate else None,split=split,
                                        parent_policy_sha256=parent_sha,teacher_sha256=teacher_sha,replay_state_max_abs_error=error,
                                        replay_physics_max_abs_error=physical_error,
                                        qualified=use,selected_failure_parent=is_candidate,auxiliary_batch_slot_not_training=not is_candidate,
                                        label_rule='Each action actually executed by fixed PPO teacher in this one continuous branch; no isolated-action copying or counterfactual stitching')
                            entry=write_case(f'data/recovery/attempts/{label}/{split}',f'seed_{meta["summary"]["seed"]}_prefix_{prefix}',meta,data)
                            all_attempts.append(entry)
                            if use:accepted[split].append(entry)
                    save('data/recovery/progress.json',dict(branch=branch,split=split,parents_processed=len(parent_records),eligible_failure_parents=eligible,
                         qualified=qualified,real_selected_expert_actions=raw_expert_actions,auxiliary_batch_expert_actions=auxiliary_expert_actions,
                         maximum_replay_state_error=maximum_error,updated_beijing=now()))
                    print(read('data/recovery/progress.json'),flush=True)
            del student
    finally:
        env.close()
    for split in accepted:
        save(f'data/recovery/{split}_manifest.json',dict(accepted=accepted[split],eligible_failure_parents=eligible[split],qualified=qualified[split],teacher_sha256=teacher_sha))
    skip=sum(eligible.values())==0
    train_actions=sum(e['length'] for e in accepted['train'])
    complete16=sum(max(0,e['length']-16+1) for e in accepted['train'])
    gates=dict(minimum_training_parents=len(accepted['train'])>=config['minimum_training_recoveries'],
               minimum_validation_parents=len(accepted['validation'])>=config['minimum_validation_recoveries'],
               minimum_real_training_actions=train_actions>=config['minimum_real_training_actions'],
               minimum_complete16_windows=complete16>=config['minimum_complete16_windows'],
               training_recovery_success=qualified['train']/max(1,eligible['train'])>=.5,
               validation_recovery_success=qualified['validation']/max(1,eligible['validation'])>=.5,
               replay=maximum_error<=config['maximum_replay_state_error'] and maximum_physics_error<=config['maximum_replay_physics_error'])
    quality=dict(accepted=bool(skip or all(gates.values())),skip_no_observed_failures=skip,gates=gates,eligible_failure_parents=eligible,
                 qualified=qualified,training_real_actions=train_actions,complete16_training_windows=complete16,
                 real_selected_expert_actions=raw_expert_actions,auxiliary_batch_expert_actions=auxiliary_expert_actions,
                 maximum_replay_state_error=maximum_error,maximum_replay_physics_error=maximum_physics_error,normalization_reused_from_teacher_training_only=True,
                 no_final_or_development_source_used=True,continuous_executed_expert_labels=True,checked_beijing=now())
    save('data/recovery/quality_report.json',quality)
    assert quality['accepted'], 'Recovery quality gates failed; no threshold relaxation or unsafe data mixing'
    save('data/recovery/collection_complete.json',dict(status='complete',quality=quality,completed_beijing=now()))


if __name__=='__main__':main()
