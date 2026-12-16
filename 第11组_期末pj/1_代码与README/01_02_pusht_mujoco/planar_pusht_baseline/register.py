"""Freeze the staged research plan before executing a model or reading test seeds."""
from pathlib import Path
import json
import hashlib
import datetime
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent


def main():
    p=ROOT/'artifacts/protocol.json'
    if p.exists():
        print('Existing registered protocol retained')
        return
    source=json.loads((BASE/'round3_20261103/artifacts/protocol.json').read_text())
    checkpoints={k:v for k,v in source['checkpoints'].items() if k.endswith('_s0')}
    protocol=dict(
        registered_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        name='Staged standard CNN + temporal U-Net Diffusion Policy, then fine pushing',
        physical_gpus=[4,7], concurrent_training_limit=1, checkpoints=checkpoints,
        original_split_sha256=hashlib.sha256((BASE/'artifacts/split.json').read_bytes()).hexdigest(),
        architecture='official DiffusionUnetHybridImagePolicy: ResNet18/GN/SpatialSoftmax + ConditionalUnet1D',
        observation=dict(rgb=[2,3,96,96],proprioception=[2,2],history='t-1,t; duplicate reset frame only',truth_inputs=False),
        action=dict(semantics='2D absolute target [x,y] pixels, environment 512x512',horizon=16,execute=8,
                    alignment='sequence starts t-1; execute predictions at indices 1..8; do not execute index0',
                    inference='official DDPM100; no speedup or candidate selection during D0/D1'),
        environment=dict(legacy=True,render_action=False,render_size=96,max_steps=300,control_dt=.1,success_coverage=.95),
        smoke_seeds=[800000,800001],
        public_acceptance_seeds=list(range(830000,830050)),
        development_seeds=list(range(840000,840020)),
        final_test_seeds=list(range(910000,910050)),
        final_test_rule='Only evaluate after every included model/controller is frozen; no final-test selection',
        stage0=dict(train=False,checkpoint='official image CNN train_0 epoch0500 score0.884; EMA',
                    gate=dict(success_min=.50,mean_max_coverage_min=.80,interface_audit='PASS'),
                    comparison='A0/A1 frozen seed0, same 50 initial states; acceptance cohort is diagnostic, not final test',
                    external_data_overlap='Audit original public train90 membership against our164/21/21 split; do not claim same-data comparison'),
        stage1=dict(label='D1',initialization='from scratch, seed42',train_episodes=164,validation_episodes=21,
                    normalizer='train164 only, official limits [-1,1]; never fit held-out episodes',
                    epochs=3050,batch_size=64,lr=1e-4,optimizer='AdamW betas .95,.999 wd1e-6',
                    warmup_steps=500,lr_scheduler='cosine',ema_power=.75,rollout_every_epochs=50,
                    checkpoint_selection='highest development mean maximum coverage; development only',
                    gate=dict(success_min=.50,mean_max_coverage_min=.80),
                    later_stages='Blocked until this one standard run is validated; no multi-model grid'),
        near_goal=dict(stage='data preparation permitted; fine-tuning only after D1 gate',
                      source='original training164 episodes only; no validation/test episodes or final rollouts',
                      episode_grouping='retain original episode identity; all windows stay in its existing partition',
                      coverage_bins=[.70,.80,.90,.95],
                      include='windows reaching coverage>=.70, emphasizing .80-.95, with paired position and angle errors',
                      limitations='original successful suffixes alone cannot supply difficult recovery states; report gaps',
                      mixed_training='D1 copy; original:NearGoal=1:1 balanced by episode; replay and validation guards',
                      oracle_recovery='additional simulated teacher data only after independently preregistered quality gate'),
        geometry=dict(label='D3',stage='after D1; one strong geometry baseline, not a grid',
                      design='predicted-keypoint CNN supervised on original train164, followed by same temporal diffusion U-Net',
                      truth_keypoints='teacher labels and optional explicitly privileged diagnostic only; never visual deployment inputs'),
        candidates=dict(stage='conditional final extension after mixed-data fine-tuning',enabled=False,
                        design='score candidate trajectories with learned geometry/motion only; truth score is oracle reference'),
        metrics=['success','max_coverage','final_coverage','pusher_direction_reversals','action_total_variation_px',
                 'coverage_cumulative_decline','block_angular_velocity_total_variation_rad_s',
                 'reversals_per100steps','action_TV_per100steps_px','coverage_decline_per100steps',
                 'angular_velocity_TV_per100steps','inference_latency_ms','steps'],
        inference_trials='one fixed diffusion noise seed per batch; paired env starts and fixed batch order; single training seed is exploratory',
        frozen_previous_weights=True)
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(protocol,indent=2,ensure_ascii=False))
    print('Registered',p)


if __name__=='__main__':main()
