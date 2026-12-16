"""Preflight actual replay pixels, accumulation, GN, image sensitivity and policy I/O."""
import inspect,time
import numpy as np
import torch
from torch import nn
from vision_model import VisionDiffusion
from vision_data import Sampler,DATA
from vision_runtime import Policy
from vision_io import S2,read_json,save_json

def run():
    torch.set_num_threads(4);torch.manual_seed(25);torch.cuda.reset_peak_memory_stats()
    rows=[read_json(p) for p in sorted(DATA.glob('episode_*.json'))]
    assert rows
    sample=Sampler(dict(episodes=[dict(rows[0],partition='train')]))
    net=VisionDiffusion().cuda().train()
    assert not any(isinstance(m,nn.modules.batchnorm._BatchNorm) for m in net.modules())
    assert not any(isinstance(m,nn.AdaptiveAvgPool2d) for m in net.encoders.modules())
    assert not ({id(p) for p in net.encoders[0].parameters()} & {id(p) for p in net.encoders[1].parameters()})
    assert list(inspect.signature(net.encode).parameters)==['robot_xy','images','augment']
    optimizer=torch.optim.AdamW(net.parameters(),lr=1e-4);losses=[];started=time.monotonic()
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        for micro in range(4):
            xy,im,a,m=[torch.as_tensor(x,device='cuda') for x in sample.sample(16)]
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=net.loss(xy,im,a,m)/4
            assert torch.isfinite(loss);loss.backward();losses.append(float(loss.detach()))
        encoder_grad=[float(e.spatial.project.weight.grad.norm()) for e in net.encoders]
        assert min(encoder_grad)>0
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
    torch.cuda.synchronize();elapsed=time.monotonic()-started
    net.eval();xy=xy[:1];im=im[:1]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        context=net.encode(xy,im);blank=net.encode(xy,torch.zeros_like(im))
    sensitivity=float((context-blank).abs().max());assert sensitivity>1e-5
    gen=torch.Generator(device='cuda').manual_seed(123)
    actions=net.sample(xy,im,gen);assert actions.shape==(1,16,2) and torch.isfinite(actions).all()
    policy=Policy(net=net,stats=sample.stats);policy.reset(42)
    obs=dict(robot_xy=sample.episodes[0]['robot_xy'][0].copy(),images=sample.episodes[0]['images'][0].copy())
    good=policy.action(obs);assert good.shape==(2,)
    rejected=False
    try:policy.action(dict(obs,object_pose=np.zeros(3)))
    except AssertionError:rejected=True
    assert rejected
    result=dict(passed=True,optimizer_updates=3,micro_batch=16,accumulation=4,effective_batch=64,training_seconds=elapsed,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,encoder_grad_norms=encoder_grad,image_ablation_context_delta=sensitivity,extra_privileged_field_rejected=rejected,no_batchnorm=True,no_global_pooling=True,independent_encoders=True,ddim_sample_shape=list(actions.shape),policy_action=good.tolist(),note='Engineering smoke test only; not a success-rate evaluation.')
    save_json(S2/'preflight.json',result);print(result,flush=True);return result

if __name__=='__main__':run()
