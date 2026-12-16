"""Preflight matched batches and masked official CNN loss, without an update."""
import numpy as np
import torch
from dp_common import ROOT, initialize, load_dp, save
from finetune_data import OriginalMasked, RecoveryMasked, PairedBatches
from finetune_model import ensure_finetune, masked_rgb_loss, normalizer_sha, sequence_mse


def main():
    initialize(42);spec=ensure_finetune()
    original=OriginalMasked('train');recovery=RecoveryMasked()
    c=PairedBatches(original,recovery,'D1C');d=PairedBatches(original,recovery,'D2')
    pairs=[]
    for i in range(3):
        bc,mc=c.next();bd,md=d.next()
        assert mc['common_original_indices']==md['common_original_indices']
        for key in ['image','agent_pos']:assert torch.equal(bc['obs'][key][:32],bd['obs'][key][:32])
        assert torch.equal(bc['action'][:32],bd['action'][:32])
        assert torch.equal(bc['action_valid'][:32],bd['action_valid'][:32])
        assert (mc['original_count'],mc['recovery_count'])==(64,0)
        assert (md['original_count'],md['recovery_count'])==(32,32)
        pairs.append(mc['common_original_indices'])
    model,_=load_dp(spec['parent']['checkpoint']);model.eval()
    assert normalizer_sha(model)==spec['normalizer_sha256']
    batch=dict(obs={k:v[:4].cuda() for k,v in bd['obs'].items()},action=bd['action'][:4].cuda(),
               action_valid=torch.ones(4,16,dtype=torch.bool,device='cuda'))
    cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state()
    with torch.inference_mode():reference=model.compute_loss(dict(obs=batch['obs'],action=batch['action']))
    torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(gpu_rng)
    with torch.inference_mode():actual=masked_rgb_loss(model,batch).mean()
    difference=float(abs(reference-actual))
    assert difference<=spec['interface_gate']['full_valid_official_loss_abs_error_max']
    prediction=torch.randn(2,16,2,requires_grad=True);target=torch.randn_like(prediction)
    valid=torch.ones(2,16,dtype=torch.bool);valid[:,0]=False;valid[:,11:]=False
    loss=sequence_mse(prediction,target,valid).mean();changed=target.clone();changed[~valid]=1e6
    assert torch.equal(loss,sequence_mse(prediction,changed,valid).mean())
    loss.backward();assert torch.equal(prediction.grad[~valid],torch.zeros_like(prediction.grad[~valid]))
    mixed=dict(obs={k:v[[0,1,32,33]].cuda() for k,v in bd['obs'].items()},
               action=bd['action'][[0,1,32,33]].cuda(),action_valid=bd['action_valid'][[0,1,32,33]].cuda())
    model.zero_grad(set_to_none=True);model.train()
    value=masked_rgb_loss(model,mixed).mean();assert torch.isfinite(value);value.backward()
    assert any(p.grad is not None for p in model.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert normalizer_sha(model)==spec['normalizer_sha256']
    normalized=model.normalizer['action'].normalize(mixed['action'])
    roundtrip=float((model.normalizer['action'].unnormalize(normalized)-mixed['action']).abs().max())
    assert roundtrip<=spec['interface_gate']['normalizer_roundtrip_px_max']
    rejected=False
    try:masked_rgb_loss(model,dict(mixed,obs=dict(mixed['obs'],true_pose=torch.zeros(4,5,device='cuda'))))
    except AssertionError:rejected=True
    assert rejected
    for i in [0,len(recovery)//2,len(recovery)-1]:
        item=recovery.index[i];z=recovery.arrays[item['path']];t=item['decision'];sample=recovery[i]
        assert np.array_equal(sample['action'][1].numpy(),z['executed_action_xy'][t].astype(np.float32))
        assert np.array_equal(sample['obs']['agent_pos'].numpy(),z['pusher_history'][t:t+2].astype(np.float32))
        expected_image=torch.from_numpy(z['RGB_history'][t:t+2].transpose(0,3,1,2).copy()).float()/255
        assert torch.equal(sample['obs']['image'],expected_image)
    result=dict(status='PASS',same_common_first32_for_three_updates=True,
        original_training_parents=len(original.groups),recovery_training_parents=len(recovery.groups),
        recovery_training_windows=len(recovery),mixture=[32,32],quality_parents_used=False,
        full_valid_official_loss_absolute_difference=difference,padding_loss_and_gradient_masked=True,
        finite_forward_backward=True,truth_actor_inputs_rejected=rejected,normalizer_unchanged=True,normalizer_roundtrip_px=roundtrip,
        diagnostic_noise_MSE=float(value.detach()),optimizer_steps=0,final_test_used=False)
    save(ROOT/'artifacts/finetune_interface_audit.json',result);print(result,flush=True)


if __name__=='__main__':main()
