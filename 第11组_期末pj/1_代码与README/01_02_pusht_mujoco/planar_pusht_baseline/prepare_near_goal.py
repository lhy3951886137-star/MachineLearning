"""Mine original train-only fine-pushing windows; no new model or optimizer."""
import numpy as np
from dp_common import ROOT,BASE,Env,coverage,read,save,sha,wrap
from dp_data import Sequences


def main():
    ds=Sequences('train');replay=ds.replay;spec=read(ROOT/'artifacts/protocol.json')
    assert sha(BASE/'artifacts/split.json')==spec['original_split_sha256']
    env=Env(legacy=True,render_action=False,render_size=96);env.seed(800000);env.reset()
    values=[];windows=[];parent_ids=[];frame_ids=[];counts={};valid_masks=[]
    ordinary={int(ds.frame_indices(i)[1]):i for i in range(len(ds))}
    for t in replay.frames(ds.episode_ids):
        t=int(t);state=np.asarray(replay.states[t],float)
        ep=int(np.searchsorted(replay.ends,t,side='right'));assert ep in ds.episode_ids
        # Replay observations are recorded body poses. Set angle BEFORE position to restore that exact pose,
        # rather than legacy reset's position-before-angle center-of-mass offset.
        env.block.angle=float(state[4]);env.block.position=tuple(state[2:4])
        cov=coverage(env)
        if cov<.70:continue
        err=float(np.linalg.norm(state[2:4]-env.goal_pose[:2]));angle=float(wrap(state[4]-env.goal_pose[2]))
        values.append([cov,err,angle]);windows.append(ordinary.get(t,-1));parent_ids.append(ep);frame_ids.append(t)
        valid_masks.append(((t-1+np.arange(16))>=replay.starts[ep])&((t-1+np.arange(16))<replay.ends[ep]))
        counts[ep]=counts.get(ep,0)+1
    env.close()
    values=np.asarray(values,float).reshape(-1,3)
    out=ROOT/'near_goal';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'train_indices.npz',sequence_index=np.asarray(windows),frame_index=np.asarray(frame_ids),
                        source_episode_id=np.asarray(parent_ids),coverage=values[:,0],position_error_px=values[:,1],angle_error_rad=values[:,2],action_valid=np.asarray(valid_masks))
    bins=np.histogram(values[:,0],bins=[.70,.80,.90,.95,1.00001])[0]
    report=dict(status='PASS' if len(windows)>=500 and len(counts)>=20 else 'INSUFFICIENT',
                source='original training164 only; real terminal actions also retained with explicit future-valid masks',
                samples=len(windows),source_episodes=len(counts),source_episode_ids=sorted(counts),
                windows_per_episode=counts,coverage_bins=['.70-.80','.80-.90','.90-.95','.95-1.0'],coverage_counts=bins.tolist(),
                train_validation_test_disjoint=True,raw_images_copied=False,
                data_index_sha256=sha(out/'train_indices.npz'),split_sha256=spec['original_split_sha256'],
                sample_alignment='obs[t-1,t]; sequence starts t-1; first executed label action index1; terminal padding must be loss-masked',
                extra_tail_windows=sum(i<0 for i in windows),
                ordinary_windows_included=sum(i>=0 for i in windows),
                quality_gate=dict(minimum_windows=500,minimum_source_episodes=20),
                hard_recovery_data_included=False,
                limitation='Successful demonstration suffixes are not an expert recovery dataset; failed/rotated/stuck near-goal states still need audited recovery data',
                training_started=False,allowed_use='only after standard D1 passes its development gate')
    if bins[2:].sum()<100:
        report['status']='INSUFFICIENT_FINE_ALIGNMENT'
        report['limitation']+='; fewer than100 real windows at coverage>=.90'
    save(out/'quality_report.json',report)
    save(ROOT/'artifacts/near_goal_tail_addendum.json',dict(
        reason='Standard pad_after7 sampler excludes final7 decision states; near-goal preparation includes them explicitly',
        data_source='same training164; no validation or test use',horizon=16,n_obs_steps=2,first_action_index=1,
        required_loss_mask='exclude all action padding and the pre-episode duplicate from denoising loss',
        standard_D1_sampler_unchanged=True,training_started=False))
    print(report,flush=True)


if __name__=='__main__':main()
