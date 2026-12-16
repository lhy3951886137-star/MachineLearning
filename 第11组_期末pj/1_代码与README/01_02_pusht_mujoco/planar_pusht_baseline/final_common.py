"""Frozen final-evaluation policies and reproducibility checks; no training."""
import gc
import os
import torch
from dp_common import ROOT, ACT, initialize, load_dp, read, sha


def initialize_final():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ['4','7']
    initialize(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def ensure_final(full=False):
    manifest=read(ROOT/'artifacts/final_source_manifest.json')
    assert sha(ROOT/'artifacts/final_protocol.json')==manifest['protocol_sha256']
    assert sha(ROOT/'artifacts/final_model_catalog.json')==manifest['model_catalog_sha256']
    for name,h in manifest['files'].items():assert sha(ROOT/name)==h,name
    for name,h in manifest['frozen_evidence'].items():assert sha(ROOT/name)==h,name
    if full:
        from finetune_model import ensure_finetune
        ensure_finetune()
        for item in read(ROOT/'artifacts/final_model_catalog.json')['models'].values():
            assert sha(item['checkpoint'])==item['checkpoint_sha256'],item['checkpoint']
            if 'predictor_checkpoint' in item:assert sha(item['predictor_checkpoint'])==item['predictor_sha256']
    return read(ROOT/'artifacts/final_protocol.json')['configuration']


def load_final(label):
    item=read(ROOT/'artifacts/final_model_catalog.json')['models'][label]
    assert sha(item['checkpoint'])==item['checkpoint_sha256']
    stats=None
    if item['kind'] in ['rgb','state']:
        payload=torch.load(item['checkpoint'],map_location='cpu',weights_only=False)
        stats=payload['stats'];model=ACT(payload['config'],pretrained=False).cuda().float().eval()
        model.load_state_dict(payload['model'],strict=True);kind=item['kind'];del payload
    elif item['kind']=='predicted_keypoint':
        from geometry_model import construct_core,load_predictor,PredictedKeypointPolicy
        assert sha(item['predictor_checkpoint'])==item['predictor_sha256']
        payload=torch.load(item['checkpoint'],map_location='cpu',weights_only=False)
        core=construct_core();core.load_state_dict(payload['ema_model'],strict=True);core=core.cuda().float().eval()
        predictor=load_predictor(item['predictor_checkpoint'],'cuda')
        model=PredictedKeypointPolicy(predictor,core).cuda().float().eval();kind='dp';del payload
    else:
        model,_=load_dp(item['checkpoint']);kind='dp'
        assert model.horizon==16 and model.n_obs_steps==2 and model.n_action_steps==8 and model.num_inference_steps==100
    gc.collect()
    return model,kind,stats,item
