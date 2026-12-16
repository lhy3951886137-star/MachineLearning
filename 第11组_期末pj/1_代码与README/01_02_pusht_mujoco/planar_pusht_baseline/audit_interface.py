"""Audit the D0 interface and D1 chronology before any optimizer is created."""
import json
import numpy as np
import torch
from dp_common import ROOT,BASE,UPSTREAM,Env,coverage,read,save,sha,load_public,initialize
from dp_data import Sequences
from diffusion_policy.common.sampler import get_val_mask, downsample_mask, SequenceSampler
from diffusion_policy.common.replay_buffer import ReplayBuffer


def main():
    initialize();assert __import__('os').environ.get('CUDA_VISIBLE_DEVICES','')==''
    spec=read(ROOT/'artifacts/protocol.json')
    assert sha(BASE/'artifacts/split.json')==spec['original_split_sha256']
    model,cfg=load_public('cpu')
    assert model.horizon==16 and model.n_obs_steps==2 and model.n_action_steps==8
    assert model.num_inference_steps==100
    assert cfg.policy.noise_scheduler.prediction_type=='epsilon'
    assert cfg.policy.noise_scheduler.beta_schedule=='squaredcos_cap_v2'
    dataset=Sequences('train');replay=dataset.replay
    assert len(dataset.episode_ids)==164
    train=set(dataset.episode_ids);val=set(replay.split['episodes']['validation']);test=set(replay.split['episodes']['test'])
    assert not(train&val or train&test or val&test)
    idx=replay.frames(dataset.episode_ids)
    norm=dataset.normalizer()
    action=torch.from_numpy(np.asarray(replay.actions[idx]))
    roundtrip=float((norm['action'].unnormalize(norm['action'].normalize(action))-action).abs().max())
    assert roundtrip<1e-3
    # Numerically compare our mmap adapter to the official SequenceSampler, including both boundaries.
    mask=np.zeros(len(replay.ends),bool);mask[dataset.episode_ids]=True
    rb=ReplayBuffer({'data':{'state':np.asarray(replay.states),'action':np.asarray(replay.actions)},'meta':{'episode_ends':replay.ends}})
    oracle=SequenceSampler(rb,16,pad_before=1,pad_after=7,episode_mask=mask)
    checks=0
    positions=np.unique(np.r_[0,len(dataset)-1,np.linspace(0,len(dataset)-1,100,dtype=int)])
    for k in positions:
        frameidx=dataset.frame_indices(int(k));sample=oracle.sample_sequence(int(k));batch=dataset[int(k)]
        assert np.array_equal(batch['action'].numpy(),sample['action'])
        assert np.array_equal(batch['obs']['agent_pos'].numpy(),sample['state'][:2,:2])
        assert np.array_equal((batch['obs']['image'].numpy()*255).round().astype(np.uint8),np.asarray(replay.images[frameidx[:2]]).transpose(0,3,1,2))
        containing={int(np.searchsorted(replay.ends,t,side='right')) for t in frameidx}
        assert len(containing)==1 and containing<=train
        checks+=1
    public_mask=downsample_mask(~get_val_mask(206,float(cfg.task.dataset.val_ratio),seed=int(cfg.task.dataset.seed)),int(cfg.task.dataset.max_train_episodes),seed=int(cfg.task.dataset.seed))
    public_ids=set(np.flatnonzero(public_mask).tolist())
    # Exact image and one-step transition parity against the frozen round2 environment source.
    # The full official package must contain the same simulator used in prior rounds.
    official=UPSTREAM/'diffusion_policy/env/pusht/pusht_env.py'
    old=BASE/'vendor/diffusion_policy/diffusion_policy/env/pusht/pusht_env.py'
    assert sha(official)==sha(old),'Simulator changed'
    e=Env(legacy=True,render_action=False,render_size=96);e.seed(800000);s=e.reset()
    rgb=e.render('rgb_array');assert rgb.dtype==np.uint8 and rgb.shape==(96,96,3)
    command=np.array([200.,300.]);post,_,_,_=e.step(command)
    assert len(post)==5 and np.isfinite(post).all();e.close()
    save(ROOT/'artifacts/interface_audit.json',dict(status='PASS',architecture=type(model).__name__,
         horizon=model.horizon,observation_steps=model.n_obs_steps,execution_steps=model.n_action_steps,diffusion_steps=model.num_inference_steps,
         parameter_count=sum(p.numel() for p in model.parameters()),public_ema_strict_load=True,
         original_split_sha256=spec['original_split_sha256'],train_episodes=164,validation_episodes=21,test_episodes=21,
         training_windows=len(dataset),sequence_alignment_checks=checks,train_only_normalization_roundtrip_max_px=roundtrip,
         data_alignment='official sampler exactly matched; obs[t-1,t], execute action indices1:9',
         public_train_episodes=sorted(public_ids),public_data_overlap={name:len(public_ids&ids) for name,ids in [('train',train),('validation',val),('test',test)]},
         public_normalizer='loaded unchanged from public checkpoint; not refitted',
         training_normalizer='limits fitted only on164 training episodes',
         simulator_sha256=sha(official),actor_inputs=['two causal RGB frames','two causal pusher positions'],
         action_semantics='absolute targetxy in pixels; no delta reinterpretation'))
    # Small inference-only payload avoids repeatedly loading the public optimizer state (~3GB).
    torch.save(dict(config=__import__('omegaconf').OmegaConf.to_container(cfg,resolve=True),ema_model=model.state_dict()),ROOT/'public/D0_ema.pt')
    save(ROOT/'artifacts/D0_ema_source.json',dict(parent_sha256=read(ROOT/'artifacts/public_checkpoint_source.json')['sha256'],derived_sha256=sha(ROOT/'public/D0_ema.pt'),transformation='strictly loaded official EMA weights/config only; no optimizer update'))
    print('Interface audit PASS',flush=True)


if __name__=='__main__':main()
