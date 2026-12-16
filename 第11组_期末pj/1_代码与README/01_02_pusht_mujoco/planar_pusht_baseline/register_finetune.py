"""Preregister two equal-budget continuations after complete recovery quality PASS."""
import datetime
from dp_common import ROOT, BASE, read, save, sha, load_dp
from recovery_data import ensure_recovery
from finetune_model import normalizer_sha

FILES=['finetune_data.py','finetune_model.py','register_finetune.py','audit_finetune.py',
       'train_finetune.py','run_finetune_stage.py','monitor_finetune.py']


def main():
    recovery=ensure_recovery();quality=read(ROOT/'recovery/quality_report.json')
    assert quality['status']=='PASS' and read(ROOT/'artifacts/recovery_data_decision.json')['accepted']
    state=read(ROOT/'artifacts/round4_status.json')
    assert state['status']=='awaiting_stage_continuation' and state['stage']=='stage4_equal_budget_D1C_D2_registration_pending'
    assert not any((ROOT/'runs'/label/'progress.json').exists() for label in ['D1C_rgb_cnn_cont_s42','D2_rgb_cnn_neargoal_s42'])
    parent=recovery['D1_parent'];model,_=load_dp(parent['checkpoint'],device='cpu');norm=normalizer_sha(model);del model
    config=dict(name='Matched same-parent standard RGB CNN Diffusion D1C versus Near-Goal D2',
        parent=parent,normalizer_sha256=norm,physical_gpus=[4,7],training_gpu=4,concurrent_training_limit=1,
        serial_order=['D1C','D2'],labels={'D1C':'D1C_rgb_cnn_cont_s42','D2':'D2_rgb_cnn_neargoal_s42'},
        initialization='both online and EMA weights copied from the SAME frozen D1 best epoch500; fresh identical optimizer/scheduler/EMA update counter',
        architecture='unchanged official ResNet18/GN/SpatialSoftmax + temporal U-Net512/1024/2048',
        observation='causal RGB[t-1,t] and pusher[t-1,t] only; no truth, teacher action or predicted keypoints',
        inference=dict(K=16,H=8,DDPM_steps=100,first_action_index=1,max_steps=300,batch_size=5),
        training=dict(seed=42,updates=10000,batch_size=64,lr=.00001,optimizer='AdamW',betas=[.95,.999],
            weight_decay=.000001,eps=1e-8,scheduler='cosine',warmup_updates=100,EMA_power=.75,
            gradient_norm_clip=1.,precision='FP32, no AMP/TF32',checkpoint_every=1000,
            validation_every=2000,normalizer='frozen D1 original164 statistics, never refit',
            loss='epsilon denoising MSE averaged over valid coordinates within each sequence, then equal mean over sequences',
            padding='both arms mask future padding and pre-episode/pre-expert action; parent D1 official loss unchanged'),
        sampling=dict(parent_balanced=True,original_partition='original train164 only',
            D1C='32 common original +32 extra original',D2='32 SAME common original +32 successful recovery',
            common_rng=2026110742,original_extra_rng=2026110743,recovery_rng=2026110744,
            recovery_train_parents=quality['successful_parent_counts']['train'],
            recovery_quality_parents_never_train=True,recovery_trajectory_group='920000 only; 921000 quality-only',
            recovery_window_count=quality['training_windows']),
        validation=dict(offline='original21 validation, masked noise MSE diagnostic only',
            development='840000-840019, same initial states and noise seed20261104+batch offset',
            checkpoint_selection='highest development mean maximum coverage; strict improvement; ties retain earlier checkpoint',
            candidate_zero='frozen D1 parent is included for BOTH arms, reported explicitly if selected',
            evaluation_updates=[2000,4000,6000,8000,10000]),
        exploratory_data_gain_gate=dict(success_no_decline=True,mean_max_coverage_decline_max=.005,
            success_gain_min=.05,mean_max_coverage_gain_min=.01,gain_rule='at least one gain threshold',
            interpretation='D2 versus equal-budget D1C only; single-seed development selection is not final independent evidence'),
        source_recovery_protocol_sha256=sha(ROOT/'artifacts/recovery_protocol.json'),
        source_quality_sha256=sha(ROOT/'recovery/quality_report.json'),
        interface_gate=dict(full_valid_official_loss_abs_error_max=.000001,normalizer_roundtrip_px_max=.0001,
            same_common_first32=True,loss_and_gradient_padding_masked=True,finite_forward_backward=True,optimizer_steps=0),
        original_ACT_D1_D3_frozen=True,final_test_used=False,
        after='Freeze both selected models, decide conditional candidate scoring on development evidence, then separately register final paired comparison',
        final_rule='910000-910049 remain sealed until ALL included models/controllers frozen')
    protocol=ROOT/'artifacts/finetune_protocol.json'
    assert not protocol.exists(),'Do not overwrite a frozen finetune registration'
    windows=read(ROOT/'recovery/training_index.json')['windows']
    allowed=set(recovery['train_parent_seeds']);assert {w['parent_seed'] for w in windows}<=allowed
    branches={}
    for name in sorted({w['path'] for w in windows}):
        metadata=read((ROOT/name).with_suffix('.json'))
        assert metadata['success'] and metadata['partition']=='train'
        assert sha(ROOT/name)==metadata['arrays_sha256'];branches[name]=metadata['arrays_sha256']
    data=dict(round_files={n:sha(ROOT/n) for n in ['recovery/quality_report.json','recovery/training_index.json',
        'recovery/collection_complete.json','artifacts/recovery_data_decision.json','artifacts/recovery_source_manifest.json',
        'artifacts/recovery_implementation_repair.json']},
        original_files={f'artifacts/{n}':sha(BASE/'artifacts'/n) for n in ['split.json','states.npy','actions.npy','images.npy','episode_ends.npy']},
        branch_arrays=branches,training_recovery_parent_seeds=sorted({w['parent_seed'] for w in windows}),
        quality_parent_data_used=False,normalizer_sha256=norm)
    save(ROOT/'artifacts/finetune_data_manifest.json',data)
    save(protocol,dict(registered_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),configuration=config))
    manifest=dict(protocol_sha256=sha(protocol),data_manifest_sha256=sha(ROOT/'artifacts/finetune_data_manifest.json'),
        files={n:sha(ROOT/n) for n in FILES})
    save(ROOT/'artifacts/finetune_source_manifest.json',manifest)
    print(dict(registered=True,protocol_sha256=sha(protocol),updates_per_arm=10000,
        source_parent_sha256=parent['checkpoint_sha256'],recovery_training_windows=len(windows),optimizer_steps=0),flush=True)


if __name__=='__main__':main()
