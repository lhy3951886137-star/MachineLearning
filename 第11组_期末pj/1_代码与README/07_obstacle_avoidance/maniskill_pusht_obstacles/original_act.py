"""Strict original 2D two-camera ACT. No layer replacement, no fitted statistics."""
import ast
from collections.abc import Callable
from itertools import chain
from types import SimpleNamespace
import math
import numpy as np
import einops
import torch
import torchvision
from torch import nn,Tensor
import torch.nn.functional as F
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.misc import FrozenBatchNorm2d
from safetensors.torch import load_file
from common import ROOT,read,sha

SOURCE_SHA='0ab8605806082228ba0ac215d7cfda0c1d6f14dbf77a80eb7eb5c3927f8e8930'


def core_type():
    path=ROOT/'vendor/lerobot/modeling_act.py'
    names={'ACT','ACTEncoder','ACTEncoderLayer','ACTDecoder','ACTDecoderLayer','create_sinusoidal_pos_embedding','ACTSinusoidalPositionEmbedding2d','get_activation_fn'}
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes}==names
    namespace=dict(globals(),ACTConfig=SimpleNamespace)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['ACT']


class OriginalACT(nn.Module):
    def __init__(self):
        super().__init__();path=ROOT/'vendor/nonofficial_act/model.safetensors';path=path if path.exists() else ROOT.parent.parent.parent/'2_模型权重/07_obstacle_avoidance/maniskill_pusht_obstacles/vendor/nonofficial_act/model.safetensors';assert sha(path)==SOURCE_SHA
        weights=load_file(str(path),device='cpu');config=read('vendor/nonofficial_act/config.json')
        assert config['relative_actions'] is False and config['n_action_steps']==50
        assert config['input_features']['observation.state']['shape']==[2] and config['output_features']['action']['shape']==[2]
        config.update(pretrained_backbone_weights=None,robot_state_feature=SimpleNamespace(shape=[2]),action_feature=SimpleNamespace(shape=[2]),
            image_features={k:SimpleNamespace(shape=v['shape']) for k,v in config['input_features'].items() if v['type']=='VISUAL'},env_state_feature=None)
        self.model=core_type()(SimpleNamespace(**config))
        core={k.removeprefix('model.'):v for k,v in weights.items() if k.startswith('model.')}
        self.model.load_state_dict(core,strict=True)
        assert all(torch.equal(v,self.model.state_dict()[k]) for k,v in core.items())
        for kind,name in [('state','normalize_inputs.buffer_observation_state'),('action','unnormalize_outputs.buffer_action')]:
            for stat in ['mean','std']:self.register_buffer(f'{kind}_{stat}',weights[name+'.'+stat].clone())
        for i,view in enumerate(['front','wrist']):
            for stat in ['mean','std']:self.register_buffer(f'image_{i}_{stat}',weights[f'normalize_inputs.buffer_observation_images_{view}.{stat}'].clone())
        self.raw_checkpoint_tensors=len(weights);self.core_checkpoint_tensors=len(core)
        self.requires_grad_(False);self.eval()

    @torch.no_grad()
    def predict(self,source_state,images):
        assert not self.training and source_state.shape[-1]==2 and len(images)==2
        normalized=[]
        for i,rgb in enumerate(images):
            assert rgb.shape[1:]==(240,240,3)
            x=rgb.permute(0,3,1,2).float()/255
            normalized.append((x-getattr(self,f'image_{i}_mean'))/getattr(self,f'image_{i}_std'))
        prediction,_=self.model({'observation.state':(source_state-self.state_mean)/self.state_std,'observation.images':normalized})
        result=prediction*self.action_std+self.action_mean
        assert result.shape[1:]==(50,2) and torch.isfinite(result).all()
        return result
