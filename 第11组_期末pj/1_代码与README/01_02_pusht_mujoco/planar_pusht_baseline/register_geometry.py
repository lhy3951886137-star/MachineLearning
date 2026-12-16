"""Preregister the single geometry pilot before any optimizer step."""
import datetime
from dp_common import ROOT,BASE,read,save,sha


FILES=['geometry_model.py','register_geometry.py','audit_geometry.py','train_geometry.py',
       'run_geometry_stage.py','monitor_geometry.py']


def main():
    assert read(ROOT/'runs/D1_rgb_cnn_s42/train_complete.json')['status']=='complete'
    assert read(ROOT/'artifacts/stage1_decision.json')['accepted']
    parent=read(ROOT/'artifacts/protocol.json')
    assert sha(BASE/'artifacts/split.json')==parent['original_split_sha256']
    for n,h in read(ROOT/'artifacts/source_manifest.json').items():assert sha(ROOT/n)==h,n
    config=dict(
      name='D3 predicted-keypoint geometry pilot; one seed, no configuration grid',
      parent_protocol_sha256=sha(ROOT/'artifacts/protocol.json'),physical_gpus=[4,7],concurrent_training_limit=1,
      original_split_sha256=parent['original_split_sha256'],train_episodes=164,validation_episodes=21,
      sealed_demonstration_test=True,final_test_used=False,
      predictor=dict(label='D3_keypoint_cnn_s42',architecture='GroupNorm heatmap U-Net channels32/64/128/256; 9 ordered keypoints',
          input='single96RGB only, white padding16, output128 heatmaps; no external weights',
          target='recorded data/keypoint world coordinates; train164 labels only',
          seed=42,epochs=120,batch_size=64,optimizer='AdamW',lr=.0003,weight_decay=.00001,
          scheduler='cosine,100 update warmup',heatmap_sigma_render_px=1.5,coordinate_loss_weight=10,
          checkpoint_selection='lowest mean validation keypoint Euclidean error',
          validation_gate=dict(mean_world_px_max=8.,p95_world_px_max=20.)),
      interface_gate=dict(zero_lag_keypoint_rmse_world_px_max=.1,render_same_frame_mae_max=.75,
          coordinate_roundtrip_world_px_max=.0001,sequence_alignment_checks=100,
          off_lag_moving_error_ratio_min=3.,truth_actor_inputs=False),
      diffusion=dict(label='D3_predicted_keypoint_dp_s42',seed=42,epochs=3050,batch_size=64,
          horizon=16,n_obs_steps=2,n_action_steps=8,first_action_index=1,ddpm_steps=100,
          down_dims=[512,1024,2048],kernel_size=5,diffusion_step_embed_dim=128,
          optimizer='AdamW betas .95,.999 wd1e-6',lr=.0001,warmup_steps=500,ema_power=.75,
          conditioning='two frozen CNN-predicted nine-keypoint sets + two pusher positions; no truth keypoints/pose/velocity',
          normalization='limits fitted on train164 predicted features and original absolute actions only',
          padding_loss='mask both future padding and pre-episode repeated action; D1 original loss remains unchanged',
          comparison_caveat='D3 is a geometry baseline, not an isolated representation-only causal comparison because padding is masked',
          rollout_every_epochs=50,checkpoint_selection='highest development840000 mean maximum coverage',
          development_gate=dict(success_min=.5,mean_max_coverage_min=.8)),
      next='After this geometry stage, separately preregister continuous expert recovery and equal-budget D1C/D2; not started here',
      final_rule='910000-910049 sealed until ALL included models/controllers frozen; single-seed exploratory')
    path=ROOT/'artifacts/geometry_protocol.json'
    if path.exists():
        old=read(path);assert old['configuration']==config,'Registered configuration cannot be changed'
    else:save(path,dict(registered_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),configuration=config))
    best=read(ROOT/'runs/D1_rgb_cnn_s42/best_validation.json');cp=ROOT/'runs/D1_rgb_cnn_s42/best.pt'
    assert sha(cp)==best['checkpoint_sha256']
    frozen=dict(checkpoint=str(cp),checkpoint_sha256=best['checkpoint_sha256'],epoch=best['epoch'],
                completed_steps=930250,development=best,final_test_used=False)
    fp=ROOT/'artifacts/D1_frozen_after_training.json'
    if fp.exists():assert read(fp)==frozen
    else:save(fp,frozen)
    manifest=dict(files={n:sha(ROOT/n) for n in FILES},
        geometry_protocol_sha256=sha(path),stage1_source_manifest_sha256=sha(ROOT/'artifacts/source_manifest.json'))
    mp=ROOT/'artifacts/geometry_source_manifest.json'
    if mp.exists():assert read(mp)==manifest,'Source revision must be explicit; do not overwrite frozen evidence'
    else:save(mp,manifest)
    print(dict(registered=True,geometry_protocol_sha256=sha(path),d1_frozen_sha256=sha(cp)),flush=True)


if __name__=='__main__':main()
