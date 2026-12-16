"""State ACT/CVAE and a compact conditional diffusion comparison model."""
import math
import torch
from torch import nn
from act_model import ACT

class HistoryCVAE(nn.Module):
    def __init__(self,dim,dropout=.1):
        super().__init__();d=256
        self.actor=ACT(state_dim=dim,dropout=dropout)
        self.obs=nn.Linear(dim,d);self.action=nn.Linear(2,d)
        self.cls=nn.Parameter(torch.randn(1,1,d)*.02)
        self.positions=nn.Parameter(torch.randn(1,18,d)*.02)
        self.posterior=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,8,1024,dropout,batch_first=True,activation='gelu'),2,enable_nested_tensor=False)
        self.latent=nn.Linear(d,64);self.z_out=nn.Linear(32,d)
        self.token_type=nn.Parameter(torch.randn(1,2,d)*.02)
    def forward(self,context,actions=None,valid=None):
        b=len(context);kl=context.new_zeros(());diag={}
        if actions is None:z=context.new_zeros((b,32))
        else:
            tokens=torch.cat([self.cls.expand(b,-1,-1),self.obs(context)[:,None],self.action(actions)],1)+self.positions
            padding=torch.cat([torch.zeros((b,2),dtype=torch.bool,device=context.device),~valid],1)
            h=self.posterior(tokens,src_key_padding_mask=padding)[:,0]
            mu,lv=self.latent(h).float().chunk(2,-1);lv=lv.clamp(-10,10)
            z=mu+torch.exp(lv*.5)*torch.randn_like(mu)
            kl=.5*(mu.square()+lv.exp()-1-lv).sum(-1).mean()
            diag=dict(active_latents=(mu.var(0,unbiased=False)>.01).sum().detach(),mean_logvar=lv.mean().detach())
        tokens=torch.cat([self.actor.state(context)[:,None],self.z_out(z)[:,None]],1)+self.token_type
        memory=self.actor.encoder(tokens)
        output=self.actor.output(self.actor.decoder(self.actor.queries.expand(b,-1,-1),memory))
        return output,kl,diag

def time_embedding(t,d=256):
    f=torch.exp(torch.arange(0,d,2,device=t.device,dtype=torch.float32)*(-math.log(10000)/d))
    a=t.float()[:,None]*f[None]
    return torch.cat([a.sin(),a.cos()],-1)

class StateDiffusion(nn.Module):
    """Conditional transformer, official DDPM training and DDIM sampling.

    This is an independent low-dimensional implementation, not the original
    diffusion-policy U-Net or a LeRobot policy-type switch.
    """
    def __init__(self,dim,dropout=.1):
        super().__init__()
        from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
        from diffusers.schedulers.scheduling_ddim import DDIMScheduler
        d=256
        self.obs=nn.Sequential(nn.Linear(dim,d),nn.GELU(),nn.Linear(d,d))
        self.time=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))
        self.action=nn.Linear(2,d);self.positions=nn.Parameter(torch.randn(1,17,d)*.02)
        self.net=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,8,1024,dropout,batch_first=True,activation='gelu'),4,enable_nested_tensor=False)
        self.out=nn.Linear(d,2)
        common=dict(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',prediction_type='epsilon',clip_sample=False)
        self.training_scheduler=DDPMScheduler(**common);self.sampling_scheduler=DDIMScheduler(**common)
    def forward(self,noisy,t,context):
        condition=self.obs(context)+self.time(time_embedding(t))
        tokens=torch.cat([condition[:,None],self.action(noisy)],1)+self.positions
        return self.out(self.net(tokens)[:,1:])
    def loss(self,context,actions,valid):
        noise=torch.randn_like(actions);t=torch.randint(0,100,(len(context),),device=context.device)
        noisy=self.training_scheduler.add_noise(actions,noise,t)
        eps=self(noisy,t,context)
        return ((eps.float()-noise).square()*valid[...,None]).sum()/(valid.sum()*2)
    @torch.inference_mode()
    def sample(self,context,generator=None):
        scheduler=self.sampling_scheduler;scheduler.set_timesteps(20,device=context.device)
        x=torch.randn((len(context),16,2),device=context.device,generator=generator)
        for t in scheduler.timesteps:
            tt=t.expand(len(context))
            with torch.autocast('cuda',dtype=torch.bfloat16):eps=self(x,tt,context).float()
            x=scheduler.step(eps,t,x,eta=0.,generator=generator).prev_sample
        return x

def build(cfg):
    if cfg['algorithm']=='diffusion':return StateDiffusion(cfg['state_dim'],cfg['dropout'])
    if cfg['use_vae']:return HistoryCVAE(cfg['state_dim'],cfg['dropout'])
    return ACT(state_dim=cfg['state_dim'],dropout=cfg['dropout'])

def act_forward(model,cfg,context,actions=None,valid=None):
    if cfg['use_vae']:return model(context,actions,valid)
    return model(context),context.new_zeros(()),{}
