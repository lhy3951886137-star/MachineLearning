"""Scratch, independent GN ResNet18 encoders + spatial keypoints + diffusion."""
import torch
from torch import nn
from torchvision.models import resnet18
from round3_models import StateDiffusion

class SpatialSoftmax(nn.Module):
    def __init__(self,channels=512,keypoints=32):
        super().__init__();self.project=nn.Conv2d(channels,keypoints,1)
    def forward(self,x):
        x=self.project(x).float();b,k,h,w=x.shape
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing='ij')
        p=x.flatten(2).softmax(-1)
        return torch.stack([(p*xx.flatten()).sum(-1),(p*yy.flatten()).sum(-1)],-1).reshape(b,k*2)

class RGBEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        backbone=resnet18(weights=None,norm_layer=lambda c:nn.GroupNorm(c//16,c))
        self.features=nn.Sequential(*list(backbone.children())[:-2]);self.spatial=SpatialSoftmax()
    def forward(self,x):return self.spatial(self.features(x))

class VisionDiffusion(nn.Module):
    def __init__(self):
        super().__init__();self.encoders=nn.ModuleList([RGBEncoder(),RGBEncoder()]);self.denoiser=StateDiffusion(260,.1)
        self.denoiser.sampling_scheduler.register_to_config(clip_sample=True,clip_sample_range=1.)
    def preprocess(self,images,augment):
        # B,time,camera,H,W,C. Crops and brightness are consistent over time.
        b,t,c,h,w,ch=images.shape;x=images.permute(0,2,1,5,3,4).reshape(b*c,t,ch,h,w)
        if augment:
            offsets=torch.randint(0,13,(b*c,2),device=x.device)
            yy=offsets[:,0,None,None]+torch.arange(116,device=x.device)[None,:,None]
            xx=offsets[:,1,None,None]+torch.arange(116,device=x.device)[None,None,:]
            x=x.permute(0,3,4,1,2)[torch.arange(b*c,device=x.device)[:,None,None],yy,xx].permute(0,3,4,1,2)
        else:x=x[...,6:122,6:122]
        x=x.float()/255.
        if augment:x=(x*torch.empty(b*c,1,1,1,1,device=x.device).uniform_(.98,1.02)).clamp(0,1)
        return x.reshape(b,c,t,ch,116,116)
    def encode(self,robot_xy,images,augment=False):
        x=self.preprocess(images,augment);b,c,t,ch,h,w=x.shape
        features=[encoder(x[:,i].reshape(b*t,ch,h,w)).reshape(b,t,64) for i,encoder in enumerate(self.encoders)]
        return torch.cat([robot_xy,*features],-1).reshape(b,260)
    def loss(self,robot_xy,images,actions,valid):
        return self.denoiser.loss(self.encode(robot_xy,images,self.training),actions,valid)
    @torch.inference_mode()
    def sample(self,robot_xy,images,generator=None):
        with torch.autocast('cuda',dtype=torch.bfloat16):context=self.encode(robot_xy,images)
        scheduler=self.denoiser.sampling_scheduler;scheduler.set_timesteps(16,device=context.device)
        x=torch.randn((len(context),16,2),device=context.device,generator=generator)
        for t in scheduler.timesteps:
            with torch.autocast('cuda',dtype=torch.bfloat16):eps=self.denoiser(x,t.expand(len(context)),context).float()
            x=scheduler.step(eps,t,x,eta=0.,generator=generator).prev_sample
        return x
