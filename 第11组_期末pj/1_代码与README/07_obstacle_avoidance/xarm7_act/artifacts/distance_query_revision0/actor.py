"""User-provided LeRobot ACT checkpoint: strict shared transfer, explicit new interfaces."""
import ast,math
from collections.abc import Callable
from itertools import chain
from types import SimpleNamespace
import numpy as np
import einops,torch,torchvision
from torch import nn,Tensor
import torch.nn.functional as F
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.misc import FrozenBatchNorm2d
from safetensors.torch import load_file
from common import ROOT,read,save,sha

INTERFACES=['encoder_robot_state_input_proj','vae_encoder_robot_state_input_proj','vae_encoder_action_input_proj','action_head']
SOURCE_SHA='0ab8605806082228ba0ac215d7cfda0c1d6f14dbf77a80eb7eb5c3927f8e8930'


def core_type():
    path=ROOT/'vendor/lerobot/modeling_act.py'
    names={'ACT','ACTEncoder','ACTEncoderLayer','ACTDecoder','ACTDecoderLayer','create_sinusoidal_pos_embedding','ACTSinusoidalPositionEmbedding2d','get_activation_fn'}
    tree=ast.parse(path.read_text());nodes=[x for x in tree.body if isinstance(x,(ast.ClassDef,ast.FunctionDef)) and x.name in names]
    assert {x.name for x in nodes}==names
    namespace=dict(globals(),ACTConfig=SimpleNamespace)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['ACT']


def config(state=17,action=7):
    c=read(ROOT/'vendor/act-pusht/config.json');c.update(pretrained_backbone_weights=None,
        robot_state_feature=SimpleNamespace(shape=[state]),action_feature=SimpleNamespace(shape=[action]),
        image_features={'front':SimpleNamespace(shape=[3,128,128]),'side':SimpleNamespace(shape=[3,128,128])},env_state_feature=None)
    return SimpleNamespace(**c)


class Actor(nn.Module):
    def __init__(self,statistics=None):
        super().__init__();self.model=core_type()(config())
        stats=statistics or dict(state_mean=[0.]*17,state_std=[1.]*17,action_mean=[0.]*7,action_std=[1.]*7)
        for k,v in stats.items():self.register_buffer(k,torch.tensor(v,dtype=torch.float32))
        self.register_buffer('image_mean',torch.tensor([.485,.456,.406])[None,:,None,None].repeat(2,1,1,1))
        self.register_buffer('image_std',torch.tensor([.229,.224,.225])[None,:,None,None].repeat(2,1,1,1))

    def forward(self,obs,actions=None,padding=None):
        assert set(obs)=={'state','images'},'Only proprioception, commanded goal and causal RGB are actor inputs'
        assert obs['state'].shape[1:]==(17,) and obs['images'].shape[1:]==(2,3,128,128)
        images=(obs['images'].float()/255-self.image_mean)/self.image_std
        batch={'observation.state':(obs['state']-self.state_mean)/self.state_std,'observation.images':[images[:,0],images[:,1]]}
        if actions is not None:
            batch['action']=(actions-self.action_mean)/self.action_std;batch['action_is_pad']=padding
        return self.model(batch)

    @torch.inference_mode()
    def predict(self,obs):
        assert not self.training
        action,_=self(obs);return action*self.action_std+self.action_mean


def transfer_initialization():
    p=ROOT/'vendor/act-pusht/model.safetensors';assert sha(p)==SOURCE_SHA
    original=load_file(str(p),device='cpu');weights={k.removeprefix('model.'):v for k,v in original.items() if k.startswith('model.')}
    original_core=core_type()(config(2,2));original_core.load_state_dict(weights,strict=True)
    del original_core
    actor=Actor();fresh={f'{n}.{p}' for n in INTERFACES for p in ['weight','bias']}
    assert fresh.issubset(weights)
    shared={k:v for k,v in weights.items() if k not in fresh}
    for k,v in shared.items():assert actor.model.state_dict()[k].shape==v.shape,k
    result=actor.model.load_state_dict(shared,strict=False)
    assert set(result.missing_keys)==fresh and not result.unexpected_keys
    for i,view in enumerate(['front','wrist']):
        actor.image_mean[i].copy_(original[f'normalize_inputs.buffer_observation_images_{view}.mean'])
        actor.image_std[i].copy_(original[f'normalize_inputs.buffer_observation_images_{view}.std'])
    assert torch.isfinite(actor.image_mean).all() and (actor.image_std>0).all()
    audit=dict(status='PASS',checkpoint_sha256=SOURCE_SHA,repository='shashuo0104/act-pusht',revision='83ebfe795dc05ecf493aa202734ddd73e835bb3f',
        original_core_strict_load=True,original_state_dimension=2,original_action_dimension=2,new_state_dimension=17,new_action_dimension=7,
        retained_core_tensors=len(shared),reinitialized_tensors=sorted(fresh),retained_scalar_values=sum(v.numel() for v in shared.values()),
        total_new_core_scalar_values=sum(v.numel() for v in actor.model.state_dict().values()),
        discarded_PushT_state_and_action_normalizers=True,image_normalization_retained=True,
        cameras='source front/wrist adapted to target fixed front/side; resolution240->128; sinusoidal spatial positions',
        architecture='source hidden512,heads8,encoder4,decoder1,VAEencoder4,FFN3200,latent32,chunk50 retained',
        official_core_source_sha256=sha(ROOT/'vendor/lerobot/modeling_act.py'),optimizer_steps=0,
        limitation='Shared tensor compatibility verified; this is transferred PushT ACT, not a pretrained xArm7 controller')
    save(ROOT/'artifacts/transfer_audit.json',audit)
    return actor,audit


def loss(output,actor,target,padding):
    prediction,(mu,logvar)=output;normalized=(target-actor.action_mean)/actor.action_std
    valid=(~padding).unsqueeze(-1);l1=((prediction-normalized).abs()*valid).sum()/(valid.sum()*7).clamp_min(1)
    kl=(-.5*(1+logvar-mu.square()-logvar.exp())).sum(-1).mean()
    total=l1+10.*kl
    assert torch.isfinite(total)
    return total,l1,kl
