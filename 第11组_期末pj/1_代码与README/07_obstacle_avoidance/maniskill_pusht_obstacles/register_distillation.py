"""Register downstream budgets/gates while the separately frozen PPO stage runs."""
from common import ROOT, read, save, sha, now


def main():
    assert read('artifacts/act_interface_audit.json')['status']=='PASS'
    assert read('artifacts/data_pipeline_audit.json')['status']=='PASS'
    assert not (ROOT/'artifacts/distillation_registration.json').exists()
    config=dict(version=1,registered_beijing=now(),branches=['official','transfer'],
        official_branch='Official ManiSkill state-ACT computation, randomly initialized; no official pretrained ACT checkpoint claimed',
        transfer_branch='Same target architecture with compatible Transformer/CVAE tensor transfer from user nonofficial2D RGB ACT; RGB backbone discarded and43D/3D interfaces rebuilt',
        hidden_dim=512,encoder_layers=4,decoder_layers=1,VAE_encoder_layers=4,heads=8,FFN=3200,latent_dim=32,
        chunk_length=50,execution_horizon=5,observations=43,actions=3,state_only=True,
        collection_envs=64,training_parents=512,validation_parents=64,training_candidate_budget=4096,validation_candidate_budget=512,
        minimum_trajectory_actions=16,minimum_complete50_windows=1000,minimum_complete_window_parents=32,
        data_quality='Every admitted trajectory actually succeeds without any prior robot/T obstacle contact; finite, continuous states, actual executed normalized EE commands; reject failed attempts and retain evidence',
        teacher_gate='Frozen PPO selected checkpoint after full registered20,971,520 environment steps; development success>=.50; best may retain step0 and must be reported honestly',
        training_seed_start=2330000,validation_seed_start=2340000,development_seeds=list(range(2320000,2320040)),development_envs=40,
        optimizer_updates=15000,batch_size=64,learning_rate=1e-4,optimizer='AdamW weight_decay1e-4',warmup_updates=100,
        schedule='Cosine to10% learning rate',KL_weight=10,max_grad_norm=1,FP32=True,AMP=False,TF32=False,seed=42,
        sampling='Uniform parents, then uniform real starting action; exact same sampler stream and optimizer settings in both branches',
        mask='Future padding excluded from VAE key attention and per-sequence normalized L1; no action chunks cross a real executed trajectory',
        normalization='Fit only admitted teacher training trajectories; freeze for both ACT branches, corrections and final evaluation',
        evaluation_interval=1000,selection='Common40 development initial states; maximize strict success then maximum coverage, keep earliest exact tie; step0 candidate included',
        validation_loss='Prior masked unnormalized action L1 diagnostic only',
        task='Official Panda-stick PushT with3 fixed random4cm cubes; same environment/controller as teacher; no direct comparison to oldxArm7 reaching success')
    save('artifacts/distillation_protocol.json',config)
    files=['state_act.py','dataset.py','data_rollout.py','collect_teacher.py','train_act.py','audit_act.py','vendor/nonofficial_act/model.safetensors',
           'vendor/maniskill_official/examples/baselines/act/act/detr/transformer.py','vendor/maniskill_official/examples/baselines/act/act/detr/detr_vae.py']
    save('artifacts/distillation_source_manifest.json',dict(protocol_sha256=sha(ROOT/'artifacts/distillation_protocol.json'),files={p:sha(ROOT/p) for p in files},registered_beijing=now()))
    save('artifacts/distillation_registration.json',dict(status='registered',source_manifests=['artifacts/rl_source_manifest.json','artifacts/distillation_source_manifest.json'],
         protocol_sha256=sha(ROOT/'artifacts/distillation_protocol.json'),required_before_execution='PPO training complete and teacher gate accepted',registered_beijing=now()))
    correction=dict(version=1,registered_beijing=now(),train_parents_per_branch=128,validation_parents_per_branch=32,parent_batch_envs=16,
        source_train_seed_start=2350000,source_validation_seed_start=2360000,
        parent_rule='Actual deterministic selected ACT rollout, same3-cube task; only parents failing strict task success are eligible',
        prefix_rule='One state per failed parent: before action40 if the failed trajectory has>40 actions; otherwise its initial visited state. Preserve early-failure type. Never choose a state after an obstacle collision',
        replay='Reset with the complete original seed list and same batch size, replay the exact logged ACT commands; compare observed state and complete physical poses/velocities',
        maximum_replay_state_error=1e-4,maximum_replay_physics_error=1e-3,maximum_expert_controls=150,
        expert='Fixed selected PPO teacher, deterministic mean; exactly one actual continuous correction branch per eligible parent; no copying isolated labels or merging counterfactual paths',
        auxiliary_slots='Batched replay may execute nonselected slots; retain and label their real traces, exclude them from recovery success denominators and all training',
        minimum_training_recoveries=8,minimum_validation_recoveries=2,minimum_real_training_actions=256,minimum_complete16_windows=100,
        training_success_gate=.5,validation_success_gate=.5,
        no_failure_case='Only if both ACT branches produce zero failed source parents: record no correction needed, keep exact aliases with0 optimizer updates; never fabricate examples',
        failure_case='Any other failed quality gate stops pipeline as needs_attention; no threshold relaxation or unsafe data mixing',
        optimizer_updates=5000,batch_size=64,learning_rate=1e-5,optimizer='AdamW weight_decay1e-4',warmup_updates=100,KL_weight=10,
        mixture='32 original teacher windows +32 qualified recovery windows per update, parent-balanced; exact same data/stream/budget in both branches',
        normalization='Reuse original teacher training-only statistics; no new fit',evaluation_interval=1000,
        checkpoint_selection='Same40 development states and same strict-success/maximum-coverage rule; frozen base ACT is step0 candidate',
        limitations='Correction-stage effect also includes5000 additional updates; no claim that all change is caused by corrections without an extra pure-data continuation control',
        final_test_sealed=True)
    save('artifacts/correction_protocol.json',correction)
    save('artifacts/correction_source_manifest.json',dict(protocol_sha256=sha(ROOT/'artifacts/correction_protocol.json'),files={p:sha(ROOT/p) for p in ['collect_corrections.py']},registered_beijing=now()))
    save('artifacts/correction_registration.json',dict(status='registered',source_manifests=['artifacts/rl_source_manifest.json','artifacts/distillation_source_manifest.json','artifacts/correction_source_manifest.json'],
         protocol_sha256=sha(ROOT/'artifacts/correction_protocol.json'),required_before_execution='Both base ACT trainings complete, then recovery quality accepted before either correction fine-tuning',registered_beijing=now()))
    print('Distillation and correction stages registered',sha(ROOT/'artifacts/distillation_protocol.json'),sha(ROOT/'artifacts/correction_protocol.json'),flush=True)


if __name__=='__main__':main()
