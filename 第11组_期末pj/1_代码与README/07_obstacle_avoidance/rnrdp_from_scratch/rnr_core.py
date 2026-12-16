"""Use the authors' unchanged Agent/loss/network; organize data and rollouts locally."""
from pathlib import Path
import ast
from collections import defaultdict
import hashlib
import json
import os
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
BASE = Path(os.environ.get('PUSHT_BASE_PROJECT', str(ROOT.parent / 'maniskill_pusht_obstacles')))
FROZEN = Path(os.environ.get('PUSHT_FROZEN_PROJECT', str(ROOT.parent / 'multi_algo_direct_eval')))
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
if Path('/etc/vulkan/icd.d/nvidia_icd.json').exists():
    os.environ.setdefault('VK_ICD_FILENAMES', '/etc/vulkan/icd.d/nvidia_icd.json')
sys.path[:0] = [str(ROOT/'python_deps'), str(ROOT/'vendor/rnrdp/rnrdp')]

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from nets.rnrdp.conditional_unet1d import ConditionalUnet1D
import gymnasium as gym


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temp.replace(path)


def default_config():
    return dict(seed=20261116, obs_dim=31, act_dim=6, obs_horizon=2,
        act_horizon=1, pred_horizon=32, num_diffusion_iters=32,
        diffusion_step_embed_dim=64, unet_dims=[64,128,256], n_groups=8,
        rnrdp_sample_t='mix', rnrdp_eval_method='laddering', eval_noise_scheduler='ddpm',
        prediction_type='epsilon', control_mode='pd_ee_delta_pose', obs_mode='state',
        batch_size=1024, lr=1e-4, weight_decay=1e-6, adam_betas=[.95,.999],
        total_iters=100000, warmup_steps=500, eval_freq=10000, num_eval_envs=10,
        validation_seeds=list(range(971116100,971116200)), max_controls=200,
        precision='bfloat16 autocast; float32 parameters, EMA and inference', dataset_action_clipping=False,
        early_stop_min_iters=50000, early_stop_patience_evaluations=3,
        padding='unchanged official padding: zero first act_dim-1 components, repeat final component',
        data_path='data/trajectory.state.pd_ee_delta_pose.cpu.h5',
        source_commit='e1030c9395e77af033161db065e9cb30467aa400',
        training_origin='random initialization; no starting checkpoint',
        selection='best native PushT validation success rate, then mean maximum coverage; target obstacle seeds excluded')


def official_objects(config, device='cuda'):
    """Compile exact original definitions without running the authors' CLI/main."""
    source_path=ROOT/'vendor/rnrdp/rnrdp/bc_rnrdp_state_ms3.py'
    text=source_path.read_text()
    parsed=ast.parse(text)
    wanted={'Agent','SmallDemoDataset_DiffusionPolicy','collect_episode_info','evaluate_rnrdp'}
    selected=[node for node in parsed.body if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in wanted]
    assert len(selected)==4
    scope=dict(torch=torch,nn=nn,np=np,F=F,rearrange=rearrange,
        DDPMScheduler=DDPMScheduler, DDIMScheduler=DDIMScheduler,
        ConditionalUnet1D=ConditionalUnet1D,Dataset=torch.utils.data.Dataset,
        device=torch.device(device),args=SimpleNamespace(**config),defaultdict=defaultdict,
        cur_iter=0,to_tensor=lambda value,device:torch.as_tensor(value,device=device),
        __name__='official_rnrdp_selected')
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(source_path),'exec'),scope)
    return scope


def make_agent(config, device='cuda'):
    space=SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf,np.inf,(2,31),np.float32),
                          single_action_space=gym.spaces.Box(-1,1,(6,),np.float32))
    return official_objects(config,device)['Agent'](space,SimpleNamespace(**config)).to(device)


def runtime(training=False):
    sys.path.insert(0,str(BASE))
    from common import init_torch,prepare_sapien
    init_torch(20261116)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.40)
    if not training: return prepare_sapien()
    return {'device':torch.cuda.get_device_name(0),'uuid':str(torch.cuda.get_device_properties(0).uuid)}


def cached_windows(config, device='cuda'):
    """Precompute identical samples from the unmodified author Dataset."""
    scope=official_objects(config,device)
    reference=scope['SmallDemoDataset_DiffusionPolicy'](str(ROOT/config['data_path']),torch.device(device),None)
    states=[];actions=[];boundaries=[];offset=0
    for obs,act in zip(reference.trajectories['observations'],reference.trajectories['actions']):
        n=len(act);idx=torch.arange(n,device=device)
        states.append(torch.stack([obs[(idx-1).clamp_min(0)],obs[idx]],dim=1))
        source=idx[:,None]+torch.arange(32,device=device)[None]
        out=act[source.clamp_max(n-1)].clone()
        beyond=source>=n
        out[:,:,:-1]=torch.where(beyond[:,:,None],torch.zeros_like(out[:,:,:-1]),out[:,:,:-1])
        actions.append(out)
        boundaries.extend([offset,offset+n-1]);offset+=n
    states=torch.cat(states).contiguous();actions=torch.cat(actions).contiguous()
    assert states.shape==(70639,2,31) and actions.shape==(70639,32,6)
    assert len(reference.trajectories['actions'])==714
    rng=np.random.default_rng(20261116)
    selected=boundaries+list(rng.integers(0,len(reference),size=128))
    for i in selected:
        expected=reference[int(i)]
        assert torch.equal(states[int(i)],expected['observations'])
        assert torch.equal(actions[int(i)],expected['actions'])
    info={'trajectories':714,'transitions':len(states),'source_sha256':sha(ROOT/config['data_path']),
          'samples_compared_bitwise_to_original':len(selected),'observation_shape':list(states.shape),
          'action_shape':list(actions.shape),'raw_action_min':float(actions.min()),'raw_action_max':float(actions.max()),
          'padding':config['padding'],'no_extra_demonstrations_generated':True}
    return states,actions,info


class RNRPolicy:
    label='RNRDP_scratch_official_state'
    description='Official RNR-DP trained from random initialization on released PushT state demonstrations'

    def __init__(self, checkpoint=None, *, agent=None, config=None):
        if agent is None:
            checkpoint=Path(checkpoint)
            values=torch.load(checkpoint,map_location='cpu',weights_only=False)
            config=values['config'];agent=make_agent(config)
            agent.load_state_dict(values['ema_agent'],strict=True)
            self.identities={'checkpoint_sha256':sha(checkpoint),'iteration':values['iteration'],
                             'data_sha256':values['data_sha256'],'config':config}
        else:self.identities={'config':config,'source':'interface audit only'}
        self.agent=agent.eval();self.config=config
        for p in self.agent.parameters():p.requires_grad_(False)
        self.models=[self.agent]

    def reset(self,count,max_steps):
        self.scheduler=DDPMScheduler(num_train_timesteps=32,beta_schedule='squaredcos_cap_v2',
                                     clip_sample=True,prediction_type='epsilon')
        self.buffer=torch.randn(32,count,6,device='cuda')
        self.timesteps=torch.arange(32,device='cuda').long()
        self.history=None

    def advance(self):
        predicted=self.agent.model(rearrange(self.buffer,'t b a -> b t a'),self.timesteps,
                                   global_cond=self.history.flatten(start_dim=1))
        predicted=rearrange(predicted,'b t a -> t b a')
        updated=torch.zeros_like(self.buffer)
        for i,k in enumerate(reversed(self.scheduler.timesteps)):
            updated[i]=self.scheduler.step(model_output=predicted[i],timestep=k,sample=self.buffer[i]).prev_sample
        action=updated[0].unsqueeze(0)
        self.buffer=torch.cat([updated[1:],torch.randn_like(action,device='cuda')],dim=0)
        return action[0]

    def action(self,observation,step):
        if self.history is None:
            self.history=observation[:,None].repeat(1,2,1)
            # Exact official laddering: f-1 idle passes, followed by the first actual pass.
            for _ in range(31): self.advance()
        else:self.history=torch.stack([self.history[:,-1],observation],dim=1)
        action=self.advance()
        return action,torch.zeros(len(observation),device='cuda',dtype=torch.int64)
