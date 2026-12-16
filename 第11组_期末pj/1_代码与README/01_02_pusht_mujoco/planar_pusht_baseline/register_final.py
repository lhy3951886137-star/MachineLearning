"""Freeze final catalog and statistical/video plan before opening910000 seeds."""
import datetime
import shutil
import subprocess
import numpy as np
from dp_common import ROOT, read, save, sha
from finetune_model import ensure_finetune

FILES=['final_common.py','register_final.py','audit_final.py','evaluate_final.py',
       'run_final.py','finalize_round4.py','export_final_videos.py','monitor_final.py']


def last_development():
    seeds=read(ROOT/'artifacts/protocol.json')['development_seeds'];rows=[]
    for seed in seeds:
        c=read(ROOT/f'outputs/D1C/development/step_10000/seed_{seed}.json')
        d=read(ROOT/f'outputs/D2/development/step_10000/seed_{seed}.json')
        assert c['initial_state']==d['initial_state'];rows.append((c['summary'],d['summary']))
    rng=np.random.default_rng(20261107);out={}
    for key in ['success','max_coverage','final_coverage']:
        delta=np.array([d[key]-c[key] for c,d in rows])
        boot=delta[rng.integers(0,20,(5000,20))].mean(1)
        out[key]=dict(D2_last_minus_D1C_last=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())
    return out


def main():
    fine=ensure_finetune();state=read(ROOT/'artifacts/round4_status.json');decision=read(ROOT/'artifacts/finetune_decision.json')
    assert state['status']=='awaiting_stage_continuation' and state['stage']=='stage5_candidate_or_final_freeze_pending'
    assert decision['status']=='complete' and not decision['exploratory_data_gain_gate_passed']
    assert decision['D1C']['checkpoint_sha256']==decision['D2']['checkpoint_sha256']==fine['parent']['checkpoint_sha256']
    assert len(state['completed_training'])==5 and not state['final_test_used']
    assert not (ROOT/'artifacts/final_protocol.json').exists() and not (ROOT/'outputs/final').exists()
    for arm,label in fine['labels'].items():assert read(ROOT/'runs'/label/'train_complete.json')['steps']==10000
    skipped=dict(enabled=False,status='not_registered_in_this_round',
        reason='Recovery data did not pass its preregistered efficacy gate; both selected continuations revert to identical frozen D1. No audited deployable future-trajectory scorer was registered.',
        development_only=True,selected_checkpoints_identical=True,
        selected_pair_note='zero differences and intervals reflect the SAME weights, not independently improved trained policies',
        fixed_last_10000_development=last_development(),final_test_used=False)
    save(ROOT/'artifacts/candidate_stage_decision.json',skipped)
    parent=read(ROOT/'artifacts/protocol.json');models={}
    for label,kind,title in [('A0','rgb','原RGB-ACT'),('A1','state','原State-ACT（真值状态参考）')]:
        entry=parent['checkpoints'][f'{kind}_n164_k16_s0'];assert sha(entry['path'])==entry['sha256']
        models[label]=dict(title=title,kind=kind,checkpoint=entry['path'],checkpoint_sha256=entry['sha256'],
            role='primary',training_seed=0,observation='single RGB+pusher' if kind=='rgb' else 'true5D state encoded6D',
            selection='previous frozen checkpoint',first_executed_action_index=0)
    public=ROOT/'public/D0_ema.pt'
    models['D0']=dict(title='官方外部预训练RGB-DP',kind='dp',checkpoint=str(public),checkpoint_sha256=sha(public),
        role='primary_external_reference',training_seed=0,external_source=read(ROOT/'artifacts/public_checkpoint_source.json'),
        observation='RGB[t-1,t]+pusher[t-1,t]',selection='first official image-CNN seed, published checkpoint',first_executed_action_index=1)
    f=read(ROOT/'artifacts/D1_frozen_after_training.json')
    models['D1']=dict(title='标准RGB-DP',kind='dp',checkpoint=f['checkpoint'],checkpoint_sha256=f['checkpoint_sha256'],
        role='primary',training_seed=42,observation='RGB[t-1,t]+pusher[t-1,t]',selection='development best epoch500',first_executed_action_index=1)
    f=read(ROOT/'geometry/frozen_D3.json');p=read(ROOT/'geometry/frozen_predictor.json')
    models['D3']=dict(title='预测关键点DP',kind='predicted_keypoint',checkpoint=f['checkpoint'],checkpoint_sha256=f['checkpoint_sha256'],
        predictor_checkpoint=p['checkpoint'],predictor_sha256=p['checkpoint_sha256'],role='primary',training_seed=42,
        observation='two causal CNN-predicted9 keypoints+pusher; no true object pose',selection='development best epoch650',first_executed_action_index=1)
    for arm in ['D1C','D2']:
        f=read(ROOT/f'finetune/frozen_{arm}.json')
        models[arm]=dict(title=f'{arm}开发选中模型',kind='dp',checkpoint=f['checkpoint'],checkpoint_sha256=f['checkpoint_sha256'],
            role='primary_selected_pipeline',training_seed=42,observation='RGB[t-1,t]+pusher[t-1,t]',
            selection=f"development best finetune step{f['best']['step']}",selected_parent_unchanged=f['complete']['selected_parent_unchanged'],first_executed_action_index=1)
        source=ROOT/'runs'/fine['labels'][arm]/'evaluated.pt';v=read(source.parent/'validation.json')
        assert v['step']==10000 and sha(source)==v['checkpoint_sha256']
        target=ROOT/'final/frozen'/f'{arm}_step10000.pt';target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists()
        shutil.copy2(source,target);assert sha(target)==v['checkpoint_sha256']
        models[arm+'_last']=dict(title=f'{arm}固定10000步末轮诊断',kind='dp',checkpoint=str(target),checkpoint_sha256=v['checkpoint_sha256'],
            role='predeclared_fixed_budget_diagnostic',training_seed=42,observation='RGB[t-1,t]+pusher[t-1,t]',
            selection='fixed10000 updates; not selected or tuned using final tests',first_executed_action_index=1)
    order=['A0','A1','D0','D1','D3','D1C','D2','D1C_last','D2_last'];seen={};owners=[]
    for label in order:
        item=models[label];assert sha(item['checkpoint'])==item['checkpoint_sha256']
        key=(item['kind'],item['checkpoint_sha256'],item.get('predictor_sha256'))
        if key in seen:item['alias_of']=seen[key]
        else:seen[key]=label;owners.append(label)
    assert owners==['A0','A1','D0','D1','D3','D1C_last','D2_last']
    catalog=dict(models=models,label_order=order,canonical_models=owners,
        alias_note='Identical selected weights/controllers share exact same-run results and raw frames; aliases are not extra independent models')
    save(ROOT/'artifacts/final_model_catalog.json',catalog)
    metrics=parent['metrics']+['final_translation_px','final_rotation_deg','pusher_path_length_px','angular_velocity_rms_rad_s']
    config=dict(name='Frozen final paired PushT comparison',cohort=parent['final_test_seeds'],n=50,
        label_order=order,unique_evaluations=owners,primary_labels=['A0','A1','D0','D1','D3','D1C','D2'],
        diagnostic_labels=['D1C_last','D2_last'],optimizer_steps=0,training_complete=5,
        physical_gpus=[4,7],maximum_parallel_evaluations=2,
        two_device_queues={'4':['D0','D3','D2_last'],'7':['A0','A1','D1','D1C_last']},
        fallback='If pre-test device parity fails, evaluate ALL canonical models serially on physicalGPU4; no controller/model changes',
        controller=dict(K=16,H=8,DDPM_steps=100,batch_size=5,max_steps=300,control_dt=.1,
            action='absolute2D target[x,y] world512, clip0..512; no MPC/rate-limit/candidate scoring at deployment',
            DP_action_indices='1:9',ACT_action_indices='0:8',noise_seed='20261104+batch offset for each canonical policy',
            simulator='unchanged Env legacy=True, render_action=False, render_size96',
            precision='FP32, no AMP/TF32, deterministic algorithms and cuDNN, math SDP'),
        interface=dict(smoke_seeds=[940000,940001],smoke_steps=16,optimizer_steps=0,
            device_action_max_abs_error_px=.001,finite_actions=True,raw_frames_same_execution=True),
        statistics=dict(metrics=metrics,mean_intervals='paired-index percentile bootstrap10000 resamples,95%',
            success_intervals='Wilson95%',bootstrap_seed=20261107,
            paired_contrasts=[['D0','A0'],['D1','A0'],['D1','A1'],['D3','D1'],['D3','A1'],
                ['D2','D1C'],['D1C_last','D1'],['D2_last','D1C_last'],['D2_last','D1']],
            alias_degenerate_interval='exact identity, not evidence that two newly trained policies generalized equally',
            inference='single-training-seed exploratory, no multiplicity-adjusted confirmatory claims'),
        media=dict(record_all_cases=True,frames='same-run96x96 pre/post RGB plus actual command/physics trace',
            failures='encode every canonical failed episode, no simulator/policy rerun',fps=10,display_scale=4,
            codec='libx264 via /usr/bin/ffmpeg',CPU_encoders=2,
            paired_seeds=[910000,910001,910002,910003,910004],paired_models=['D1','D3','D1C_last','D2_last']),
        checkpoints_frozen_before_unseal=True,final_reselection_allowed=False,
        candidates_enabled=False,candidate_decision_sha256=sha(ROOT/'artifacts/candidate_stage_decision.json'),
        limitations=['single training seed family','D0 external pretraining overlaps local held-out demonstrations',
            'ACT single observation versus DP two observations; different capacity/training budgets',
            'D3 also uses masked padded loss and keypoint supervision',
            'D1C/D2 selected checkpoints are aliases of D1; fixed-last diagnostics are separate'])
    assert config['cohort']==list(range(910000,910050))
    save(ROOT/'artifacts/final_protocol.json',dict(registered_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),configuration=config))
    evidence=['artifacts/protocol.json','artifacts/source_manifest.json','artifacts/geometry_protocol.json',
        'artifacts/geometry_source_manifest.json','artifacts/finetune_protocol.json','artifacts/finetune_source_manifest.json',
        'artifacts/finetune_decision.json','artifacts/candidate_stage_decision.json','geometry/frozen_D3.json',
        'finetune/frozen_D1C.json','finetune/frozen_D2.json']
    save(ROOT/'artifacts/final_source_manifest.json',dict(protocol_sha256=sha(ROOT/'artifacts/final_protocol.json'),
        model_catalog_sha256=sha(ROOT/'artifacts/final_model_catalog.json'),files={n:sha(ROOT/n) for n in FILES},
        frozen_evidence={n:sha(ROOT/n) for n in evidence}))
    print(dict(registered=True,primary_labels=7,diagnostic_labels=2,unique_frozen_policies=7,
        protocol_sha256=sha(ROOT/'artifacts/final_protocol.json'),final_test_unsealed=False),flush=True)


if __name__=='__main__':main()
