"""Sealed independent layouts, frozen models, one durable physical rollout per policy."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','2')
os.environ.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID')
import hashlib
import time
import numpy as np
import torch
from common import ROOT,read,save,sha,now,init_torch,prepare_sapien
from official_ppo import load_official
from data_rollout import load_teacher,load_student,rollout,write_case
from env_factory import make_env

LABELS=['PPO_official','PPO_obstacle','ACT_official','ACT_transfer','ACT_official_corrected','ACT_transfer_corrected']


def load(label):
    if label=='PPO_official':
        return load_official(ROOT/'vendor/official_ppo.pt',43).cuda().eval(),sha(ROOT/'vendor/official_ppo.pt'),'vendor/official_ppo.pt','ppo'
    if label=='PPO_obstacle':
        model,digest=load_teacher()
        return model,digest,'runs/ppo/best.pt','ppo'
    model,digest=load_student(label)
    return model,digest,f'runs/{label}/best.pt','act'


def signature(model,kind):
    h=hashlib.sha256(kind.encode())
    # PPO critic and exploration variance do not affect deterministic deployment.
    weights=model.actor_mean.state_dict() if kind=='ppo' else model.state_dict()
    for key,value in sorted(weights.items()):
        value=value.detach().cpu().contiguous()
        h.update(key.encode());h.update(str(value.shape).encode());h.update(str(value.dtype).encode());h.update(value.numpy().tobytes())
    return h.hexdigest()


def verify_sources():
    for filename in read('artifacts/final_registration.json')['source_manifests']:
        for name,expected in read(filename)['files'].items():
            assert sha(ROOT/name)==expected,(filename,name)


def main():
    init_torch();prepare_sapien()
    from legacy_control import enable
    enable();verify_sources()
    config=read('artifacts/final_protocol.json')
    assert read('data/teacher/quality_report.json')['accepted']
    assert read('data/recovery/quality_report.json')['accepted']
    catalog_path=ROOT/'artifacts/final_model_catalog.json'
    if not catalog_path.exists():
        models=[];canonical={}
        fixture=next((ROOT/'preflight/data_fixture').glob('*.npz'))
        with np.load(fixture) as z: x=torch.as_tensor(z['state_pre'][:2],device='cuda')
        for label in LABELS:
            model,digest,path,kind=load(label)
            with torch.no_grad(): prediction=model.action(x) if kind=='ppo' else model.predict(x)
            assert torch.isfinite(prediction).all()
            ident=signature(model,kind);alias=canonical.get(ident)
            if alias is None:canonical[ident]=label
            models.append(dict(label=label,canonical=alias or label,alias_of=alias,checkpoint=path,checkpoint_sha256=digest,
                deterministic_actor_signature=ident,kind=kind,execution_horizon=1 if kind=='ppo' else 5,
                observation='Identical43D privileged simulation state;3D normalized EE delta action; no RGB actor',
                role='Official resource, zero-trained obstacle reference' if label=='PPO_official' else 'Selected by development before final unsealing'))
            del model
        save('artifacts/final_model_catalog.json',dict(status='frozen',models=models,final_protocol_sha256=sha(ROOT/'artifacts/final_protocol.json'),frozen_beijing=now()))
        save('artifacts/final_interface_audit.json',dict(status='PASS',finite_on_training_fixture=True,all_selected_checkpoints_verified=True,
             actor_signature_aliasing=True,optimizer_updates=0,final_layouts_used=0,checked_beijing=now()))
    catalog=read('artifacts/final_model_catalog.json')
    for row in catalog['models']:assert sha(ROOT/row['checkpoint'])==row['checkpoint_sha256']
    if not (ROOT/'artifacts/final_test_unseal.json').exists():
        save('artifacts/final_test_unseal.json',dict(status='unsealed_after_freeze',catalog_sha256=sha(catalog_path),
            protocol_sha256=sha(ROOT/'artifacts/final_protocol.json'),seeds=config['seeds'],batch_envs=config['batch_envs'],
            no_future_model_selection=True,unsealed_beijing=now()))
    assert read('artifacts/final_test_unseal.json')['catalog_sha256']==sha(catalog_path)
    canonical_rows=[r for r in catalog['models'] if r['canonical']==r['label']]
    env=make_env(config['batch_envs']);completed=[];reference={}
    try:
        for row in canonical_rows:
            label=row['label'];model,digest,_,kind=load(label);entries=[]
            for offset in range(0,len(config['seeds']),config['batch_envs']):
                seeds=config['seeds'][offset:offset+config['batch_envs']]
                journal=ROOT/f'evaluation/journals/{label}/batch_{offset:03d}.pt'
                folder=ROOT/f'evaluation/{label}'
                existing=[(folder/f'seed_{s}.json').exists() or (folder/f'seed_{s}.npz').exists() for s in seeds]
                if journal.exists():
                    payload=torch.load(journal,map_location='cpu',weights_only=False)
                    assert payload['checkpoint_sha256']==digest and payload['seeds']==seeds
                    cases=payload['cases']
                else:
                    assert not any(existing),'Partial final output without journal; preserve evidence and review, never rerun implicitly'
                    cases=rollout(model,kind,env,seeds,record_images=True)
                    journal.parent.mkdir(parents=True,exist_ok=True);temp=journal.with_suffix('.tmp.pt')
                    torch.save(dict(checkpoint_sha256=digest,seeds=seeds,cases=cases,recorded_beijing=now()),temp);temp.replace(journal)
                for meta,data in cases:
                    seed=meta['summary']['seed']
                    initial=(np.asarray(meta['initial_observation'],np.float32),np.asarray(meta['initial_physics'],np.float32),data['images_pre'][0])
                    if seed in reference:
                        assert all(np.array_equal(a,b) for a,b in zip(initial,reference[seed])),f'Paired initial physical/RGB state mismatch: {label}/{seed}'
                    else:reference[seed]=tuple(a.copy() for a in initial)
                    meta.update(label=label,checkpoint_sha256=digest,final_protocol_sha256=sha(ROOT/'artifacts/final_protocol.json'),
                        canonical_policy=label,same_run_frames_and_commands=True,maximum_controls=150)
                    jp=folder/f'seed_{seed}.json';ap=folder/f'seed_{seed}.npz'
                    if jp.exists():
                        old=read(jp.relative_to(ROOT));assert old==meta and ap.exists()
                        with np.load(ap) as z:assert set(z.files)==set(data) and all(np.array_equal(z[k],data[k]) for k in z.files)
                        entry=dict(metadata=str(jp.relative_to(ROOT)),arrays=str(ap.relative_to(ROOT)),sha256=sha(ap),metadata_sha256=sha(jp),seed=seed,length=len(data['action']),success=meta['summary']['success'])
                    elif ap.exists():
                        # Finish this exact journal commit; do not overwrite or rerun its original physical trajectory.
                        with np.load(ap) as z:assert set(z.files)==set(data) and all(np.array_equal(z[k],data[k]) for k in z.files)
                        save(jp.relative_to(ROOT),meta)
                        entry=dict(metadata=str(jp.relative_to(ROOT)),arrays=str(ap.relative_to(ROOT)),sha256=sha(ap),metadata_sha256=sha(jp),seed=seed,length=len(data['action']),success=meta['summary']['success'])
                    else:entry=write_case(f'evaluation/{label}',f'seed_{seed}',meta,data)
                    entries.append(entry)
                save(f'evaluation/{label}/progress.json',dict(label=label,episodes=len(entries),target=100,updated_beijing=now()))
                print(label,len(entries),'/100',flush=True)
                verify_sources();assert sha(ROOT/row['checkpoint'])==digest
            save(f'evaluation/{label}/complete.json',dict(status='complete',episodes=100,entries=entries,checkpoint_sha256=digest,completed_beijing=now()))
            completed.append(label);del model;torch.cuda.empty_cache()
    finally:env.close()
    save('evaluation/final_complete.json',dict(status='complete',labels=LABELS,canonical_policies=completed,
        actual_episodes=100*len(completed),same_initial_observation_physics_RGB=True,each_physical_trajectory_recorded_once=True,
        catalog_sha256=sha(catalog_path),protocol_sha256=sha(ROOT/'artifacts/final_protocol.json'),completed_beijing=now()))


if __name__=='__main__':main()
