"""No-optimizer preflight for causal inputs, continuous labels and teacher physics."""
import time
import numpy as np
import torch
from dp_common import ROOT, Env, coverage, initialize, load_dp, read, save, wrap
from recovery_data import (CausalD1, action_indices, causal_observation,
                           ensure_recovery, masked_noise_mse)


def main():
    initialize();spec=ensure_recovery();gate=spec['quality_gate']
    # Every label is an index in one branch, and executed index1 equals time t.
    length=24;checks=0
    for t in range(length):
        ids,valid=action_indices(t,length)
        assert ids[1]==t and valid[1]
        raw=t-1+np.arange(16)
        assert np.array_equal(ids[valid],raw[valid])
        assert np.all((raw[valid]>=0)&(raw[valid]<length))
        checks+=1
    assert not action_indices(0,length)[1][0]
    assert not action_indices(length-1,length)[1][2:].any()
    p=torch.randn(2,16,2,requires_grad=True);target=torch.randn_like(p)
    valid=torch.ones(2,16,dtype=torch.bool);valid[:,0]=False;valid[:,12:]=False
    loss=masked_noise_mse(p,target,valid)
    altered=target.detach().clone();altered[~valid]=1e6
    assert torch.equal(loss,masked_noise_mse(p,altered,valid))
    loss.backward();assert torch.equal(p.grad[~valid],torch.zeros_like(p.grad[~valid]))
    from recovery_oracle import plan_task,restore
    physics=[];frames=[];pushers=[];started=time.time()
    for i,seed in enumerate(spec['audit_seeds']):
        env=Env(legacy=True,render_action=False,render_size=96);env.seed(seed);state=env.reset()
        # Synthetic near-goal audit fixture, never included in recovery training.
        snap=env.snapshot();snap['state']=[226.,247.,262.+i,258.,np.pi/4+.08]
        snap.update(agent_velocity=[0.,0.],block_velocity=[0.,0.],block_angular_velocity=0.)
        restore(env,snap);previous=np.asarray(snap['state'][:2])
        for j in range(3):
            previous=previous+np.array([1.,.5]);env.step(previous)
        before=env.snapshot();frame=env.render('rgb_array')
        teacher=plan_task(dict(snapshot=before,previous_command=previous.tolist(),DP_action=[254.,254.],rng_seed=seed))
        command=np.asarray(teacher['action_xy']);state,_,_,_=env.step(command)
        diff=state-np.asarray(teacher['predicted_next_snapshot']['state']);diff[4]=wrap(diff[4])
        physics.append(dict(seed=seed,position_error_px=float(np.linalg.norm(diff[:4])),angle_error_rad=float(abs(diff[4])),
            target_change_px=float(np.linalg.norm(command-previous)),candidate_count=teacher['candidate_count']))
        frames.append([frame,env.render('rgb_array')]);pushers.append([before['state'][:2],state[:2]])
        env.close()
    errors=np.asarray([r['position_error_px'] for r in physics]);angles=np.asarray([r['angle_error_rad'] for r in physics])
    assert errors.mean()<=gate['mean_one_step_position_error_px_max']
    assert np.quantile(errors,.95)<=gate['p95_one_step_position_error_px_max']
    assert angles.mean()<=gate['mean_one_step_angle_error_rad_max']
    assert all(x['target_change_px']<=gate['command_change_px_max'] for x in physics)
    model,cfg=load_dp(spec['D1_parent']['checkpoint']);actor=CausalD1(model)
    assert model.horizon==16 and model.n_obs_steps==2 and model.n_action_steps==8 and model.num_inference_steps==100
    obs=causal_observation(frames,pushers,'cuda')
    rejected=False
    try:actor.predict(dict(obs,true_pose=torch.ones(2,5,device='cuda')))
    except AssertionError:rejected=True
    assert rejected
    with torch.inference_mode():
        model.kwargs['generator']=torch.Generator(device='cuda').manual_seed(929900)
        output=actor.predict(obs)
        values=torch.tensor([[250.,260.],[0.,512.]],device='cuda')
        roundtrip=float((model.normalizer['action'].unnormalize(model.normalizer['action'].normalize(values))-values).abs().max())
    assert roundtrip<=gate['normalizer_roundtrip_px_max']
    # Exact prefix replay must reproduce both pose and same-frame RGB.
    env=Env(legacy=True,render_action=False,render_size=96);env.seed(929901);state=env.reset()
    commands=[np.clip(state[:2]+[j*.5,j*.25],0,512) for j in range(12)]
    for command in commands:state,_,_,_=env.step(command)
    picture=env.render('rgb_array');reference=state.copy();env.close()
    env=Env(legacy=True,render_action=False,render_size=96);env.seed(929901);env.reset()
    for command in commands:state,_,_,_=env.step(command)
    state_error=float(np.abs(state-reference).max())
    image_error=float(np.abs(picture.astype(float)-env.render('rgb_array').astype(float)).mean());env.close()
    assert state_error<=gate['prefix_replay_state_error_max'] and image_error<=gate['prefix_replay_RGB_mae_max']
    result=dict(status='PASS',sequence_alignment_checks=checks,padding_loss_and_gradient_masked=True,
        truth_actor_input_rejected=rejected,normalizer_roundtrip_px=roundtrip,
        prefix_replay_state_error=state_error,prefix_replay_RGB_mae=image_error,physics_cases=physics,
        mean_one_step_position_error_px=float(errors.mean()),planning_seconds=time.time()-started,
        output_shape=list(output.shape),optimizer_steps=0,recovery_training_samples_used=0,
        audit_fixture_not_training=True,final_test_used=False)
    save(ROOT/'artifacts/recovery_interface_audit.json',result);print(result,flush=True)


if __name__=='__main__':main()
