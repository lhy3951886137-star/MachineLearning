"""Freeze all layout groups, budgets, selection and interfaces before formal collection."""
import py_compile
from common import ROOT,read,save,sha,beijing


def main():
    assert not (ROOT/'artifacts/protocol.json').exists()
    assert read(ROOT/'artifacts/model_interface_audit.json')['status']=='PASS'
    assert read(ROOT/'artifacts/physics_interface_audit.json')['status']=='PASS'
    assert read(ROOT/'artifacts/evaluation_smoke_audit.json')['status']=='PASS'
    protocol=dict(registered_beijing=beijing(),task='xArm7 reach a commanded3D position while avoiding three fixed random cubes',physical_gpu=2,
        initialization=dict(repo='shashuo0104/act-pusht',revision='83ebfe795dc05ecf493aa202734ddd73e835bb3f',path='checkpoints/last/pretrained_model/model.safetensors',
            sha256='0ab8605806082228ba0ac215d7cfda0c1d6f14dbf77a80eb7eb5c3927f8e8930',bytes=206463376,shared_tensors=226,reinitialized_interface_tensors=8),
        robot=dict(source='google-deepmind/mujoco_menagerie/ufactory_xarm7',revision='370c43965323c0944b433b202aac5058b5f907a9',
            full_original_meshes=True,seven_arm_joints=True,gripper='held open; not predicted',mujoco_version='3.3.7'),
        environment=dict(control_hz=20,physics_timestep=.002,substeps=25,max_steps=240,box_count=3,box_edge_m=.1,
            boxes='mocap fixed per episode in3D workspace; random positions and yaw; at least one blocks direct joint interpolation',
            geometry_rejection='fixed goal/start joint limits, collision-free endpoints, goal in recorded workspace and displacement0.2-0.5m; no policy-based rejection',
            goal_workspace_m=dict(x=[.16,.7],y=[-.45,.45],z=[.18,.75]),success_position_error_m=.025,success_quiet_joint_velocity_norm_rad_s=.18,
            success_hold_steps=10,any_obstacle_or_self_collision_means_failure=True,collision_signed_distance_threshold_m=0.,
            max_actuator_target_delta_per_step_rad=.06,teacher_clearance_m=.030,teacher_max_target_increment_rad=.015),
        actor=dict(inputs='only current causal front/side RGB128, own7 joint positions and7 velocities, commanded3D goal',state_dimension=17,action_dimension=7,
            no_obstacle_pose_or_teacher_input=True,chunk=50,execute_prefix=5,latent=32,hidden=512,encoder_layers=4,decoder_layers=1,vae_encoder_layers=4,heads=8,feedforward=3200,
            normalization='image stats retained from checkpoint; proprio/actions fitted only on base_train and frozen thereafter',future_padding_loss_masked=True,
            loss='valid-action normalized L1 +10KL',inference='zero latent; no planner fallback or truth-based shielding'),
        demonstrations=dict(
            base_train=dict(count=96,seed_start=1100000,attempt_budget=192,obstacles=False),base_val=dict(count=16,seed_start=1110000,attempt_budget=48,obstacles=False),
            obstacle_train=dict(count=160,seed_start=1200000,attempt_budget=480,obstacles=True),obstacle_val=dict(count=32,seed_start=1210000,attempt_budget=96,obstacles=True)),
        teacher=dict(planner='joint-space RRT-Connect max4000 iterations, deterministic shortcutting; truth is teacher-only',
            acceptance='actual executed continuous trajectory reaches goal and holds10 steps; zero obstacle/self collisions; preserve all rejected attempts',
            labels='same real continuous executed7-joint actuator targets; no stitched branches; RGB sampled before each command'),
        training=dict(base=dict(updates=3000,batch=16,lr=.00001,interface_lr=.0001,train_split='base_train',validation_split='base_val',validation_every=500),
            finetune=dict(updates=6000,batch=16,lr=.00001,interface_lr=.00001,train_split='obstacle_train',validation_split='obstacle_val',validation_every=500)),
        optimizer='AdamW wd1e-4; clip grad norm1;100-update warmup then cosine to10%lr;FP32 AMP/TF32off;seed42;one training at a time',
        selection='Strict lower supervised prior masked normalized L1, four fixed time windows per every validation parent; step0 parent is candidate; no final layout selection',
        final_layout_seeds=list(range(1300000,1300050)),final_models=['base','finetune'],maximum_actual_final_episodes=100,
        model_alias_rule='If selected finetune retains step0, tensor-content equality must hold; alias_of base reuses the same raw evaluations',
        final_unseal='only after both training tasks truly complete and selected models+controllers freeze; no test tuning/replacement/rerun',
        statistics='success/collision Wilson95; mean and paired layout differences bootstrap10000 seed20261116; one training seed, exploratory',
        videos='All failures and fixed first5 independent layouts per result label, from same-run raw frames, no model/simulator rerun',
        smoke_seeds=[1999000,1999001,1999002],PushT_BID_GPU0_or_frozen_artifacts_modified=False)
    files={}
    for p in sorted(ROOT.glob('*.py')):
        py_compile.compile(str(p),doraise=True);files[p.name]=sha(p)
    files['PROTOCOL.md']=sha(ROOT/'PROTOCOL.md')
    assets={}
    for d in ['vendor/ufactory_xarm7','vendor/lerobot','vendor/act-pusht']:
        for p in sorted((ROOT/d).rglob('*')):
            if p.is_file() and '__pycache__' not in str(p):assets[str(p.relative_to(ROOT))]=sha(p)
    assets['runs/initialization.pt']=sha(ROOT/'runs/initialization.pt')
    save(ROOT/'artifacts/protocol.json',protocol)
    save(ROOT/'artifacts/source_manifest.json',dict(protocol_sha256=sha(ROOT/'artifacts/protocol.json'),files=files,assets=assets))
    save(ROOT/'artifacts/status.json',dict(status='registered',stage='waiting_for_gpu2',completed_training=[],registered_training=['base','finetune'],running={},updated_beijing=beijing()))
    print(dict(status='registered',protocol_sha256=sha(ROOT/'artifacts/protocol.json'),source_files=len(files),frozen_asset_files=len(assets)),flush=True)


if __name__=='__main__':main()
