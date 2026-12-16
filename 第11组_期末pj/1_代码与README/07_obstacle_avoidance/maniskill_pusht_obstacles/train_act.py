"""Equal-budget state ACT initialization comparison and correction fine-tuning."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','2')
os.environ.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID')
import argparse
import math
import time
import numpy as np
import torch
from common import ROOT, read, save, sha, init_torch, prepare_sapien, now
from state_act import StateACT, initialize, loss
from dataset import Windows, teacher_sets
from env_factory import make_env
from data_rollout import rollout


def evaluate(model, env, seeds):
    cases=rollout(model,'act',env,seeds,False)
    initial=np.asarray([meta['initial_observation'] for meta,_ in cases],np.float32)
    with np.load(ROOT/'preflight/ppo_development_initial_states.npz') as z:
        assert np.array_equal(initial,z['observations']), 'Common development initial states changed'
    values=[meta['summary'] for meta,_ in cases]
    return dict(n=len(cases),success=float(np.mean([v['success'] for v in values])),collision=float(np.mean([v['collision'] for v in values])),
                maximum_coverage=float(np.mean([v['maximum_coverage'] for v in values])),terminal_coverage=float(np.mean([v['terminal_coverage'] for v in values])))


def snapshot(label, name, model, statistics, step, selected, protocol_name):
    path=ROOT/f'runs/{label}/{name}.pt';path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp.pt')
    torch.save(dict(actor={k:v.detach().cpu() for k,v in model.state_dict().items()},statistics=statistics,step=step,selected=selected,
                    protocol_sha256=sha(ROOT/protocol_name)),temp)
    temp.replace(path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--branch',choices=['official','transfer'],required=True);parser.add_argument('--phase',choices=['base','correction'],required=True);args=parser.parse_args()
    init_torch();prepare_sapien()
    from legacy_control import enable
    enable()
    base=args.phase=='base';suffix='' if base else '_corrected';label='ACT_'+args.branch+suffix
    protocol_name='artifacts/distillation_protocol.json' if base else 'artifacts/correction_protocol.json';config=read(protocol_name)
    assert not (ROOT/f'runs/{label}/progress.json').exists(), 'Existing training must be reviewed before any restart'
    original,validation,statistics=teacher_sets()
    recovery=None
    if base:
        model=initialize(args.branch,statistics)
    else:
        parent=read(f'runs/ACT_{args.branch}/train_complete.json');path=ROOT/f'runs/ACT_{args.branch}/best.pt'
        assert sha(path)==parent['checkpoint_sha256']
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        model=StateACT(statistics);model.load_state_dict(checkpoint['actor'],strict=True)
        quality=read('data/recovery/quality_report.json');assert quality['accepted']
        if quality.get('skip_no_observed_failures'):
            # No fictitious correction updates or independent strategy when no source failures exist.
            snapshot(label,'best',model,statistics,0,parent['best_development'],protocol_name)
            save(f'runs/{label}/train_complete.json',dict(status='skipped_no_observed_failures',updates=0,alias_of='ACT_'+args.branch,
                 checkpoint_sha256=sha(ROOT/f'runs/{label}/best.pt'),best_development=parent['best_development'],completed_beijing=now()))
            return
        recovery=Windows(read('data/recovery/train_manifest.json')['accepted'])
    model=model.cuda().float();optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=1e-4)
    rng=np.random.default_rng(42);steps=config['optimizer_updates'];env=make_env(40)
    best={}
    def inspect(step):
        nonlocal best
        model.eval();mae=[]
        with torch.inference_mode():
            for state,target,padding in validation.validation():
                state,target,padding=state.cuda(),target.cuda(),padding.cuda()
                prediction=model.predict(state);valid=(~padding).unsqueeze(-1)
                mae.append(float(((prediction-target).abs()*valid).sum()/(valid.sum()*3).clamp_min(1)))
        metrics=evaluate(model,env,list(range(2320000,2320040)))
        result=dict(step=step,validation_prior_masked_L1=float(np.mean(mae)),**metrics)
        save(f'runs/{label}/validation.json',result)
        if not best or (result['success'],result['maximum_coverage'])>(best['success'],best['maximum_coverage']):
            best=result;snapshot(label,'best',model,statistics,step,best,protocol_name);save(f'runs/{label}/best_validation.json',best)
        model.train()
    try:
        inspect(0);started=time.time()
        for step in range(1,steps+1):
            batch=original.batch(rng,64 if recovery is None else 32)
            if recovery is not None:
                other=recovery.batch(rng,32)
                batch=tuple(torch.cat([a,b],0) for a,b in zip(batch,other))
            state,target,padding=[x.cuda() for x in batch]
            optimizer.zero_grad(set_to_none=True)
            total,l1,kl=loss(model,model(state,target,padding),target,padding)
            total.backward();gradient=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True))
            warm=min(1,step/100);cosine=.1+.9*.5*(1+math.cos(math.pi*max(0,step-100)/max(1,steps-100)))
            for group in optimizer.param_groups:group['lr']=config['learning_rate']*warm*cosine
            optimizer.step()
            if step%100==0 or step==steps:
                row=dict(label=label,step=step,total_steps=steps,masked_normalized_action_L1=float(l1.detach()),KL=float(kl.detach()),loss=float(total.detach()),
                         gradient_norm_before_clip=gradient,best_development=best,elapsed_seconds=time.time()-started,updated_beijing=now(),physical_gpu=2)
                save(f'runs/{label}/progress.json',row);print(row,flush=True)
            if step%config['evaluation_interval']==0 or step==steps:
                inspect(step)
        snapshot(label,'last',model,statistics,steps,best,protocol_name)
        save(f'runs/{label}/train_complete.json',dict(status='complete',updates=steps,selected_step=best['step'],best_development=best,
             checkpoint_sha256=sha(ROOT/f'runs/{label}/best.pt'),last_checkpoint_sha256=sha(ROOT/f'runs/{label}/last.pt'),
             protocol_sha256=sha(ROOT/protocol_name),parent_retained=bool(not base and best['step']==0),completed_beijing=now()))
    finally:
        env.close()


if __name__=='__main__':
    main()
