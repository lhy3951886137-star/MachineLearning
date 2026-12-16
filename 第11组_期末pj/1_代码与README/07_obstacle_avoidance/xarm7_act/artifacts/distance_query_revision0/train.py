"""Two serial stages: transferred ACT control adaptation, then obstacle finetuning."""
import argparse,time,math
import numpy as np
import torch
from common import ROOT,read,save,sha,verify,init_torch,beijing
from actor import Actor,loss
from data import Episodes,statistics


@torch.inference_mode()
def validate(actor,data):
    actor.eval();numerator=0.;denominator=0;windows=0
    for obs,target,pad in data.validation_batches():
        prediction,_=actor(obs);valid=(~pad).unsqueeze(-1)
        numerator+=float(((prediction-(target-actor.action_mean)/actor.action_std).abs()*valid).sum())
        denominator+=int(valid.sum())*7;windows+=len(target)
    assert windows==len(data.episodes)*4 and denominator>0
    value=numerator/denominator;assert np.isfinite(value)
    return dict(prior_masked_normalized_L1=value,validation_parents=len(data.episodes),validation_windows=windows,all_registered_validation_parents_covered=True,
        parent_seeds=[x['seed'] for x in data.manifest['accepted']])


def checkpoint(folder,name,actor,step,validation):
    path=folder/name;temp=path.with_suffix('.tmp.pt')
    torch.save(dict(actor=actor.state_dict(),step=step,validation=validation,normalization_sha256=sha(ROOT/'artifacts/normalization.json'),protocol_sha256=sha(ROOT/'artifacts/protocol.json')),temp)
    temp.replace(path)


def train(stage):
    verify();init_torch();spec=read(ROOT/'artifacts/protocol.json')['training'][stage];folder=ROOT/'runs'/stage;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'train_complete.json').exists():return
    stats=statistics();data=Episodes(spec['train_split']);val=Episodes(spec['validation_split']);actor=Actor(stats).cuda().float()
    if stage=='base':
        initial=torch.load(ROOT/'runs/initialization.pt',map_location='cpu',weights_only=False)
        actor.model.load_state_dict(initial['model'],strict=True);actor.image_mean.copy_(initial['image_mean']);actor.image_std.copy_(initial['image_std'])
    else:actor.load_state_dict(torch.load(ROOT/'runs/base/best.pt',map_location='cuda',weights_only=False)['actor'],strict=True)
    head=[];shared=[]
    for name,p in actor.named_parameters():
        (head if any(f'model.{x}.' in name for x in ['encoder_robot_state_input_proj','vae_encoder_robot_state_input_proj','vae_encoder_action_input_proj','action_head']) else shared).append(p)
    optimizer=torch.optim.AdamW([dict(params=shared,lr=spec['lr']),dict(params=head,lr=spec['interface_lr'])],weight_decay=.0001)
    def schedule(step):
        if step<100:return max(1e-3,(step+1)/100)
        return .1+.9*.5*(1+math.cos(math.pi*(step-100)/max(1,spec['updates']-100)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    rng=np.random.default_rng(42);start=0;best=float('inf');best_step=0
    resume=folder/'resume.pt'
    if resume.exists():
        c=torch.load(resume,map_location='cuda',weights_only=False);actor.load_state_dict(c['actor']);optimizer.load_state_dict(c['optimizer']);scheduler.load_state_dict(c['scheduler'])
        start=c['step'];best=c['best'];best_step=c['best_step'];rng.bit_generator.state=c['numpy_rng'];torch.set_rng_state(c['torch_rng'].cpu());torch.cuda.set_rng_state(c['cuda_rng'].cpu())
    else:
        baseline=validate(actor,val);best=baseline['prior_masked_normalized_L1'];checkpoint(folder,'best.pt',actor,0,baseline)
        save(folder/'best_validation.json',dict(step=0,**baseline,parent_candidate=stage=='finetune'))
    started=time.time()
    for step in range(start+1,spec['updates']+1):
        actor.train();obs,target,pad=data.sample(rng,spec['batch']);optimizer.zero_grad(set_to_none=True)
        total,l1,kl=loss(actor(obs,target,pad),actor,target,pad);total.backward()
        norm=torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True);optimizer.step();scheduler.step()
        if step==1 or step%25==0:
            p=dict(stage=stage,step=step,total_steps=spec['updates'],masked_action_L1=float(l1),KL=float(kl),loss=float(total),gradient_norm=float(norm),
                elapsed_seconds=time.time()-started,updated_beijing=beijing(),physical_gpu=2,best_step=best_step,best_validation_prior_L1=best)
            save(folder/'progress.json',p)
            with (folder/'metrics.jsonl').open('a') as f:
                import json
                f.write(json.dumps(p)+'\n')
            if step%500==0:print(p,flush=True)
        if step%spec['validation_every']==0 or step==spec['updates']:
            v=validate(actor,val);save(folder/'validation.json',dict(step=step,**v))
            if v['prior_masked_normalized_L1']<best:
                best=v['prior_masked_normalized_L1'];best_step=step;checkpoint(folder,'best.pt',actor,step,v)
                save(folder/'best_validation.json',dict(step=step,**v,parent_candidate=False))
            checkpoint(folder,'last.pt',actor,step,v)
            torch.save(dict(actor=actor.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),step=step,best=best,best_step=best_step,
                numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),resume.with_suffix('.tmp.pt'))
            resume.with_suffix('.tmp.pt').replace(resume)
    save(folder/'train_complete.json',dict(status='complete',stage=stage,updates=spec['updates'],best_step=best_step,best_validation_prior_L1=best,
        best_sha256=sha(folder/'best.pt'),last_sha256=sha(folder/'last.pt'),seed=42,physical_gpu=2,completed_beijing=beijing(),
        selection='Fixed supervised validation prior L1; independent layouts never used for selection',parent_retained=stage=='finetune' and best_step==0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['base','finetune'],required=True);train(p.parse_args().stage)
