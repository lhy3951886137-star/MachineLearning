"""Collect only actual successful zero-obstacle-contact PPO trajectories."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','2')
os.environ.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID')
import json
import numpy as np
import torch
from common import ROOT, read, save, sha, init_torch, prepare_sapien, now
from env_factory import make_env
from data_rollout import load_teacher, rollout, write_case


def main():
    init_torch(); prepare_sapien()
    from legacy_control import enable
    enable()
    config = read('artifacts/distillation_protocol.json')
    assert read('artifacts/ppo_teacher_decision.json')['accepted']
    assert not (ROOT/'data/teacher/progress.json').exists(), 'Review existing collection evidence before resuming'
    teacher, model_sha = load_teacher()
    env = make_env(config['collection_envs'])
    splits = {}
    try:
        for split, target, budget, first_seed in [('train',config['training_parents'],config['training_candidate_budget'],2330000),
                                                  ('validation',config['validation_parents'],config['validation_candidate_budget'],2340000)]:
            accepted, attempted, successful = [], [], 0
            for offset in range(0, budget, config['collection_envs']):
                if len(accepted) == target:
                    break
                seeds = list(range(first_seed+offset,first_seed+offset+config['collection_envs']))
                cases = rollout(teacher,'ppo',env,seeds,record_images=(split=='train' and offset==0))
                for meta, data in cases:
                    success = bool(meta['summary']['success'])
                    successful += int(success)
                    eligible = success and not meta['summary']['collision'] and len(data['action']) >= 16
                    use = eligible and len(accepted) < target
                    meta.update(parent_id=f"teacher/{split}/{meta['summary']['seed']}", split=split, teacher_sha256=model_sha,
                                qualified=use, qualification='Actual success, no robot/T obstacle contacts, at least16 real controls, finite/continuous trace',
                                rejection=None if use else ('fixed_quota_already_filled' if eligible else 'failure_contact_or_too_short'))
                    entry = write_case(f'data/teacher/attempts/{split}',f"seed_{meta['summary']['seed']}",meta,data)
                    attempted.append(entry)
                    if use:
                        accepted.append(entry)
                save('data/teacher/progress.json',dict(split=split,accepted=len(accepted),target=target,attempted=len(attempted),
                     success_among_attempts=successful/max(1,len(attempted)),updated_beijing=now(),teacher_sha256=model_sha))
                print(read('data/teacher/progress.json'),flush=True)
            save(f'data/teacher/{split}_manifest.json',dict(split=split,accepted=accepted,attempts=attempted,teacher_sha256=model_sha,
                 successful_attempts=successful,target=target,seed_group_start=first_seed))
            assert len(accepted) == target, f'{split} successful continuous trajectory quota not reached; no gate relaxation'
            splits[split] = accepted
    finally:
        env.close()
    train_states, train_actions = [], []
    full_windows, full_parents = 0, 0
    for entry in splits['train']:
        with np.load(ROOT/entry['arrays']) as z:
            train_states.append(z['state_pre']); train_actions.append(z['action'])
            assert np.array_equal(z['state_pre'][1:],z['state_post'][:-1])
        windows = max(0,entry['length']-50+1)
        full_windows += windows; full_parents += int(windows>0)
    assert full_windows >= config['minimum_complete50_windows'] and full_parents >= config['minimum_complete_window_parents']
    state, action = np.concatenate(train_states), np.concatenate(train_actions)
    statistics = dict(state_mean=state.mean(0).tolist(),state_std=state.std(0).clip(.01).tolist(),
                      action_mean=action.mean(0).tolist(),action_std=action.std(0).clip(.01).tolist())
    save('data/teacher/statistics.json',statistics)
    train_ids={e['seed'] for e in splits['train']};val_ids={e['seed'] for e in splits['validation']}
    assert not train_ids & val_ids
    quality=dict(accepted=True,training_parents=len(train_ids),validation_parents=len(val_ids),real_training_actions=len(action),
                 complete50_training_windows=full_windows,parents_with_complete_windows=full_parents,normalization_train_only=True,
                 future_padding_must_be_masked=True,continuous_actual_expert_commands=True,teacher_sha256=model_sha,checked_beijing=now())
    save('data/teacher/quality_report.json',quality)
    save('artifacts/teacher_data_manifest.json',dict(teacher_sha256=model_sha,training=splits['train'],validation=splits['validation'],
         statistics_sha256=sha(ROOT/'data/teacher/statistics.json'),quality=quality))
    save('data/teacher/collection_complete.json',dict(status='complete',quality=quality,manifest_sha256=sha(ROOT/'artifacts/teacher_data_manifest.json'),completed_beijing=now()))


if __name__ == '__main__':
    main()
