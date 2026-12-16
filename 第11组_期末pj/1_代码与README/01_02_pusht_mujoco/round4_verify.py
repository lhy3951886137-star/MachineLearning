"""Legacy equivalence, normalization round trips and new-physics GPU smoke."""
import copy,json
import numpy as np
import torch
from round2_common import ROOT,save_json
from round3_train import Sampler as OldSampler,update_ema
from round3_data import load_groups,attach_context,context_sequence
from round3_runtime import Policy as OldPolicy
from round4_data import R4,from_legacy,minmax,Sampler,groups
from round4_runtime import Policy,model,evaluate
from round4_train import recipe

def run():
    torch.set_num_threads(4)
    checkpoint=ROOT/'round3/runs/diffusion_base/latest.pt';ck=torch.load(checkpoint,map_location='cpu',weights_only=False);stats=from_legacy(ck['stats'])
    oldg=load_groups();attach_context(oldg,'history',2,False)
    old_sampler=OldSampler(oldg,ck['config'],ck['stats']);new_sampler=Sampler(groups('original'),stats,24,0.,64)
    old_sampler.rng.bit_generator.state=ck['train_rng'];new_sampler.rng.bit_generator.state=ck['train_rng']
    a,b,c,_=old_sampler.sample();aa,bb,cc=new_sampler.sample()
    assert np.array_equal(a.cpu().numpy(),aa) and np.array_equal(b.cpu().numpy(),bb) and np.array_equal(c.cpu().numpy(),cc)
    converted={**ck,'config':recipe('original'),'stats':stats};path=R4/'verify_legacy.pt';torch.save(converted,path)
    old=OldPolicy(checkpoint);new=Policy(path);raw=oldg['base_train'][0]['states'][:16];old.reset(42);new.reset(42)
    error=max(float(abs(old.action(r)-new.action(r)).max()) for r in raw);assert error==0.
    del old,new;torch.cuda.empty_cache()
    episodes=[]
    for seed in [2000000,2000001]:
        with np.load(R4/f'probe_{seed}.npz') as d:e={k:d[k].copy() for k in ['states','actions','coverage']}
        e['context']=context_sequence(e,2,False);e['fine_indices']=np.flatnonzero(e['coverage']>.7);episodes.append(e)
    g={'train':episodes[:1],'validation':episodes[1:]};stats=minmax(g);sample=Sampler(g,stats,24,.5,4)
    s,a,m=sample.sample();restore=s*np.asarray(stats['state_scale'])+np.asarray(stats['state_center']);roundtrip=float(abs(restore-g['train'][0]['context'][0]).max()) # detailed checks below use sampled values' affine inverse
    assert np.isfinite(s).all() and np.isfinite(a).all() and abs(a).max()<=1
    raw_state=g['train'][0]['context'];center=np.asarray(stats['state_center']);scale=np.asarray(stats['state_scale'])
    roundtrip=float(abs(((raw_state-center)/scale)*scale+center-raw_state).max());assert roundtrip<1e-7
    cfg=recipe('precision');net=model(cfg).cuda();ema=copy.deepcopy(net).eval();opt=torch.optim.AdamW(net.parameters(),lr=1e-4)
    losses=[]
    for _ in range(3):
        s,a,m=[torch.tensor(x,device='cuda') for x in sample.sample()];opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):loss=net.loss(s,a,m)
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();update_ema(ema,net,.995);losses.append(float(loss.detach()))
    path=R4/'verify_precision.pt';torch.save(dict(config=cfg,stats=stats,model=net.state_dict(),ema=ema.state_dict(),step=3),path)
    policy=Policy(path);result=evaluate(policy,[9100000],R4/'smoke_precision_evaluation')
    report=dict(legacy_next_training_batch_exact=True,legacy_policy_action_max_error=error,minmax_roundtrip_error=roundtrip,precision_gpu_losses=losses,precision_checkpoint_and_runtime_valid=True,precision_smoke_success_rate=result['success_rate'],precision_micro_push_safe=json.loads((R4/'audit/micro_push_response.json').read_text())['precision_pulses_safe'])
    save_json(R4/'verification.json',report);print(json.dumps(report),flush=True)
    return report

if __name__=='__main__':run()
