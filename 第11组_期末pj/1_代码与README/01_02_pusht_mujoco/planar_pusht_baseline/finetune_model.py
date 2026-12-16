"""Original official RGB architecture; matched per-sequence masked denoising."""
import hashlib
import torch
from dp_common import ROOT, BASE, read, sha
from recovery_data import ensure_recovery


def normalizer_sha(model):
    h=hashlib.sha256()
    for k,v in sorted(model.normalizer.state_dict().items()):
        array=v.detach().cpu().contiguous().numpy()
        h.update(k.encode());h.update(str(array.dtype).encode());h.update(str(array.shape).encode());h.update(array.tobytes())
    return h.hexdigest()


def sequence_mse(predicted,target,valid):
    weights=valid.to(predicted.dtype)[...,None].expand_as(predicted)
    assert (weights.sum((1,2))>0).all()
    return ((predicted-target).square()*weights).sum((1,2))/weights.sum((1,2))


def masked_rgb_loss(model,batch):
    assert set(batch['obs'])=={'image','agent_pos'}
    assert model.obs_as_global_cond and model.horizon==16 and model.n_obs_steps==2
    nobs=model.normalizer.normalize(batch['obs'])
    actions=model.normalizer['action'].normalize(batch['action'])
    encoder_input={k:v[:,:2].reshape(-1,*v.shape[2:]) for k,v in nobs.items()}
    features=model.obs_encoder(encoder_input).reshape(len(actions),-1)
    condition=model.mask_generator(actions.shape)
    assert not condition.any(), 'This registered actor uses global visual conditioning only'
    noise=torch.randn(actions.shape,device=actions.device)
    times=torch.randint(0,model.noise_scheduler.config.num_train_timesteps,(len(actions),),device=actions.device).long()
    noisy=model.noise_scheduler.add_noise(actions,noise,times)
    predicted=model.model(noisy,times,local_cond=None,global_cond=features)
    assert model.noise_scheduler.config.prediction_type=='epsilon'
    return sequence_mse(predicted,noise,batch['action_valid'])


def ensure_finetune():
    ensure_recovery()
    manifest=read(ROOT/'artifacts/finetune_source_manifest.json')
    assert sha(ROOT/'artifacts/finetune_protocol.json')==manifest['protocol_sha256']
    for name,h in manifest['files'].items():assert sha(ROOT/name)==h,name
    data=read(ROOT/'artifacts/finetune_data_manifest.json')
    assert sha(ROOT/'artifacts/finetune_data_manifest.json')==manifest['data_manifest_sha256']
    for name,h in data['round_files'].items():assert sha(ROOT/name)==h,name
    for name,h in data['original_files'].items():assert sha(BASE/name)==h,name
    for name,h in data['branch_arrays'].items():assert sha(ROOT/name)==h,name
    assert read(ROOT/'recovery/quality_report.json')['status']=='PASS'
    assert read(ROOT/'artifacts/recovery_data_decision.json')['accepted']
    return read(ROOT/'artifacts/finetune_protocol.json')['configuration']
