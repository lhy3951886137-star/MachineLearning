"""Frozen visual keypoints and a single causal, masked low-dimensional DP."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from dp_common import ROOT, Replay, read, sha
from dp_data import Sequences
from diffusers import DDPMScheduler
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.policy.diffusion_unet_lowdim_policy import DiffusionUnetLowdimPolicy


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())


class KeypointCNN(nn.Module):
    """Heatmap U-Net, no external weights; 9 ordered world-coordinate points."""
    def __init__(self):
        super().__init__()
        self.e0=block(3,32); self.e1=block(32,64); self.e2=block(64,128); self.e3=block(128,256)
        self.d2=block(384,128); self.d1=block(192,64); self.d0=block(96,32)
        self.head=nn.Conv2d(32,9,1)
        grid=torch.arange(128,dtype=torch.float32)-16
        self.register_buffer('world_grid',grid*(512/96),persistent=True)

    def forward(self, image, return_heatmaps=False):
        assert image.ndim==4 and image.shape[1:]==(3,96,96)
        x=F.pad(image,(16,16,16,16),value=1.)
        a=self.e0(x); b=self.e1(F.max_pool2d(a,2)); c=self.e2(F.max_pool2d(b,2)); d=self.e3(F.max_pool2d(c,2))
        x=self.d2(torch.cat([F.interpolate(d,size=c.shape[-2:],mode='bilinear',align_corners=False),c],1))
        x=self.d1(torch.cat([F.interpolate(x,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        x=self.d0(torch.cat([F.interpolate(x,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1))
        logits=self.head(x); p=logits.flatten(2).softmax(-1).reshape_as(logits)
        kx=(p.sum(-2)*self.world_grid).sum(-1); ky=(p.sum(-1)*self.world_grid).sum(-1)
        points=torch.stack([kx,ky],-1)
        return (points,logits) if return_heatmaps else points

    def loss(self, image, labels):
        points,logits=self(image,True)
        pix=labels*(96/512)+16
        grid=torch.arange(128,device=image.device,dtype=image.dtype)
        dx=grid[None,None,None,:]-pix[:,:,0,None,None]
        dy=grid[None,None,:,None]-pix[:,:,1,None,None]
        gaussian=torch.exp(-(dx.square()+dy.square())/(2*1.5**2))
        gaussian=gaussian/gaussian.sum((-1,-2),keepdim=True).clamp_min(1e-12)
        heatmap=-(gaussian.flatten(2)*logits.flatten(2).log_softmax(-1)).sum(-1).mean()
        coordinate=F.smooth_l1_loss(points/512,labels/512,beta=.01)
        return heatmap+10*coordinate


class KeypointFrames(torch.utils.data.Dataset):
    def __init__(self, partition):
        assert partition in ['train','validation']
        self.replay=Replay()
        with np.load(ROOT/'geometry/labels.npz') as f:
            self.ids=f[partition+'_frame_ids']; self.labels=f[partition+'_keypoints']
        expected=self.replay.frames(self.replay.split['episodes'][partition])
        assert np.array_equal(self.ids,expected)

    def __len__(self):return len(self.ids)

    def __getitem__(self,i):
        image=np.asarray(self.replay.images[int(self.ids[i])]).transpose(2,0,1).copy()
        return torch.from_numpy(image).float()/255,torch.from_numpy(self.labels[i].copy())


def masked_mse(prediction, target, valid):
    weight=valid.to(prediction.dtype)[...,None].expand_as(prediction)
    assert weight.sum()>0
    return ((prediction-target).square()*weight).sum()/weight.sum()


class MaskedKeypointDiffusion(DiffusionUnetLowdimPolicy):
    def compute_loss(self,batch):
        obs=self.normalizer['obs'].normalize(batch['obs'])
        action=self.normalizer['action'].normalize(batch['action'])
        cond=obs[:,:2].reshape(obs.shape[0],-1)
        noise=torch.randn_like(action)
        times=torch.randint(0,100,(len(action),),device=action.device)
        noisy=self.noise_scheduler.add_noise(action,noise,times)
        predicted=self.model(noisy,times,global_cond=cond)
        return masked_mse(predicted,noise,batch['action_valid'])


def construct_core():
    model=ConditionalUnet1D(input_dim=2,global_cond_dim=40,diffusion_step_embed_dim=128,
                           down_dims=[512,1024,2048],kernel_size=5,n_groups=8,cond_predict_scale=True)
    scheduler=DDPMScheduler(num_train_timesteps=100,beta_start=.0001,beta_end=.02,
        beta_schedule='squaredcos_cap_v2',variance_type='fixed_small',clip_sample=True,prediction_type='epsilon')
    return MaskedKeypointDiffusion(model,scheduler,horizon=16,obs_dim=20,action_dim=2,
        n_action_steps=8,n_obs_steps=2,num_inference_steps=100,obs_as_global_cond=True,oa_step_convention=True)


def load_predictor(path=None,device='cpu'):
    path=Path(path or ROOT/'runs/D3_keypoint_cnn_s42/best.pt')
    c=torch.load(path,map_location='cpu',weights_only=False)
    model=KeypointCNN();model.load_state_dict(c['model'],strict=True)
    model=model.to(device).float().eval()
    for p in model.parameters():p.requires_grad_(False)
    return model


class PredictedKeypointPolicy(nn.Module):
    """Deployment boundary: only current/history RGB and pusher positions."""
    def __init__(self, predictor, diffusion):
        super().__init__();self.predictor=predictor;self.diffusion=diffusion

    @property
    def kwargs(self):return self.diffusion.kwargs

    def reset(self):self.diffusion.reset()

    @torch.no_grad()
    def features(self,obs):
        assert set(obs)=={'image','agent_pos'},'Truth/extra inputs forbidden'
        images=obs['image'];pusher=obs['agent_pos']
        assert images.shape[1:]==(2,3,96,96) and pusher.shape[1:]==(2,2)
        k=self.predictor(images.reshape(-1,3,96,96)).reshape(len(images),2,18)
        return torch.cat([k,pusher],-1)

    def predict_action(self,obs):
        return self.diffusion.predict_action({'obs':self.features(obs)})


class KeypointSequences(Sequences):
    def __init__(self,partition='train'):
        super().__init__(partition)
        self.features=np.load(ROOT/'geometry/predicted_features.npy',mmap_mode='r')

    def __getitem__(self,i):
        f=self.frame_indices(i);_,_,s0,s1=self.indices[i]
        return dict(obs=torch.from_numpy(np.asarray(self.features[f[:2]],np.float32).copy()),
                    action=torch.from_numpy(np.asarray(self.replay.actions[f],np.float32).copy()),
                    action_valid=torch.from_numpy((np.arange(16)>=s0)&(np.arange(16)<s1)))

    def normalizer(self):
        ids=self.replay.frames(self.replay.split['episodes']['train'])
        features=np.asarray(self.features[ids]);assert np.isfinite(features).all()
        n=LinearNormalizer();n.fit(dict(obs=features,action=np.asarray(self.replay.actions[ids])),last_n_dims=1,mode='limits')
        return n


def ensure_sources():
    m=read(ROOT/'artifacts/geometry_source_manifest.json')
    for n,h in m['files'].items():assert sha(ROOT/n)==h,f'Frozen source changed: {n}'
    assert sha(ROOT/'artifacts/geometry_protocol.json')==m['geometry_protocol_sha256']
    assert sha(ROOT/'artifacts/source_manifest.json')==m['stage1_source_manifest_sha256']
    for n,h in read(ROOT/'artifacts/source_manifest.json').items():assert sha(ROOT/n)==h,f'Parent source changed: {n}'
    frozen=read(ROOT/'artifacts/D1_frozen_after_training.json')
    assert sha(frozen['checkpoint'])==frozen['checkpoint_sha256'],'Frozen D1 changed'
