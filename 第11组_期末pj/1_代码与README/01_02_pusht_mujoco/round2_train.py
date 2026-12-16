"""Regularized State-ACT; all held-out rollouts use the same causal features."""
import argparse,json,math,random,time,hashlib
import numpy as np
import torch
from act_model import ACT
from round2_common import ROOT,R2,FEATURE_DIM,Policy,features,perturb,evaluate,save_json
from round2_data import datasets

def train(with_recovery=False,steps=20000,eval_every=2000,eval_count=50,run_name=None,vision=False):
    torch.set_num_threads(4);torch.manual_seed(24);np.random.seed(24);random.seed(24)
    torch.backends.cuda.matmul.allow_tf32=True
    run=R2/'runs'/(run_name or ('state_recovery' if with_recovery else 'state_geometry'));run.mkdir(parents=True,exist_ok=True)
    if (run/'complete.json').exists():return json.loads((run/'complete.json').read_text())
    groups=datasets(with_recovery,with_images=vision);trainset=groups['base_train']+groups['recovery_train']
    train_features=np.concatenate([features(e['states'],e['velocities']) for e in trainset])
    all_actions=np.concatenate([e['actions'] for e in trainset])
    mean=train_features.mean(0);std=train_features.std(0).clip(.01);std[18]=max(std[18],.05)
    am=all_actions.mean(0);astd=all_actions.std(0).clip(.1)
    stats=dict(mean=mean.tolist(),std=std.tolist(),action_mean=am.tolist(),action_std=astd.tolist())
    cfg=dict(feature_version='relative_velocity_v1',feature_dim=FEATURE_DIM,vision=vision,use_vae=False,dropout=.2,weight_decay=.001,lr=5e-5,backbone_lr=1e-5 if vision else None,steps=steps,batch_size=16 if vision else 32,chunk_size=16,n_action_steps=1,temporal_ensemble=None,eval_every=eval_every,eval_seeds=list(range(900000,900000+eval_count)),with_recovery=with_recovery,position_noise_m=.001,angle_noise_rad=.01,terminal_sampling_probability=.4,recovery_sampling_probability=.5 if with_recovery else 0,seed=24,train_sources=[e['source'] for e in trainset],validation_sources=[e['source'] for e in groups['base_validation']+groups['recovery_validation']],source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['round2_train.py','round2_common.py','act_model.py']})
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text())!=cfg:raise RuntimeError('Immutable run config differs; use a new run directory')
    save_json(run/'config.json',cfg);save_json(run/'stats.json',stats)
    model=ACT(vision=vision,state_dim=FEATURE_DIM,dropout=.2).cuda()
    params=[dict(params=[p for n,p in model.named_parameters() if not n.startswith('backbone.')],lr=cfg['lr'])]
    if vision:params.append(dict(params=model.backbone.parameters(),lr=1e-5))
    optimizer=torch.optim.AdamW(params,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:min(1.,(s+1)/200)*.5*(1+math.cos(math.pi*min(max(s-200,0)/(steps-200),1))))
    rng=np.random.default_rng(24);start=0;best=(-1.,-1.,-float('inf'))
    if (run/'latest.pt').exists():
        ck=torch.load(run/'latest.pt',map_location='cpu',weights_only=False)
        assert ck['config']==cfg
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler'])
        start=ck['step'];best=tuple(ck['best_key']);rng.bit_generator.state=ck['rng'];torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
    def sample(validation=False):
        raws=[];vels=[];targets=[];masks=[];images=[]
        for _ in range(cfg['batch_size']):
            pool=groups['base_validation' if validation else 'base_train']
            extra=groups['recovery_validation' if validation else 'recovery_train']
            if extra and rng.random()<.5:pool=extra
            e=pool[int(rng.integers(len(pool)))];n=len(e['actions'])
            terminal=not validation and rng.random()<.4
            t=int(rng.integers(max(0,n-max(60,n//4)) if terminal else 0,n))
            count=min(16,n-t);target=np.zeros((16,2),np.float32);target[:count]=(e['actions'][t:t+count]-am)/astd
            raws.append(e['states'][t]);vels.append(e['velocities'][t]);targets.append(target);masks.append(np.arange(16)<count)
            if vision:images.append(e['images'][t].transpose(2,0,1))
        raw=np.asarray(raws);vel=np.asarray(vels)
        if not validation:raw,vel=perturb(raw,vel,rng)
        ff=(features(raw,vel)-mean)/std
        batch=[torch.as_tensor(a,device='cuda') for a in [ff,np.asarray(targets),np.asarray(masks)]]
        batch.append(torch.as_tensor(np.asarray(images),device='cuda') if vision else None)
        return batch
    def checkpoint(step,path='latest.pt'):
        ck=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),config=cfg,stats=stats,step=step,best_key=best,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        tmp=run/(path+'.tmp');torch.save(ck,tmp);tmp.replace(run/path)
    elapsed_offset=0.;started=time.monotonic();losses=[]
    def validate(step):
        nonlocal best
        model.eval();val=[]
        with torch.inference_mode():
            for _ in range(30):
                s,a,mask,im=sample(True)
                with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(s,im)
                val.append(float(((pred-a).abs()*mask[...,None]).sum()/(mask.sum()*2)))
        checkpoint(step)
        policy=Policy(run/'latest.pt',1)
        save_json(run/'status.json',dict(status='evaluating',step=step,total_steps=steps,eval_episodes=eval_count))
        result=evaluate(policy,cfg['eval_seeds'],run/f'eval_{step:06d}')
        result.update(step=step,validation_l1=float(np.mean(val)))
        key=(result['success_rate'],result['mean_max_coverage'],-result['validation_l1'])
        if key>best:best=key;checkpoint(step,'best.pt')
        checkpoint(step)
        save_json(run/f'eval_{step:06d}'/'summary.json',result)
        save_json(run/f'eval_{step:06d}'/'validation_complete.json',result)
        print(json.dumps({k:v for k,v in result.items() if k!='episodes'}),flush=True)
        del policy;model.train()
        return result
    step=start;completed_step=start
    try:
        if start and start%eval_every==0 and not (run/f'eval_{start:06d}'/'validation_complete.json').exists():validate(start)
        model.train()
        for step in range(start+1,steps+1):
            if (ROOT/'STOP_REQUESTED').exists():raise InterruptedError('Stop requested')
            s,a,mask,im=sample();optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(s,im);loss=((pred-a).abs()*mask[...,None]).sum()/(mask.sum()*2)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(grad):raise RuntimeError('Nonfinite gradients')
            optimizer.step();scheduler.step();losses.append(float(loss.detach()))
            completed_step=step
            if step%100==0 or step==1:
                row=dict(status='training',step=step,total_steps=steps,loss=float(np.mean(losses)),seconds=time.monotonic()-started,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9)
                save_json(run/'status.json',row)
                with (run/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True);losses=[]
            if step%eval_every==0 or step==steps:validate(step)
    except InterruptedError:
        checkpoint(completed_step);save_json(run/'status.json',dict(status='stopped',step=completed_step,total_steps=steps));return None
    result=dict(steps=steps,best_validation_success=best[0],best_validation_coverage=best[1],seconds=time.monotonic()-started)
    save_json(run/'complete.json',result);save_json(run/'status.json',dict(status='complete',**result))
    del model,optimizer;torch.cuda.empty_cache()
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--recovery',action='store_true');p.add_argument('--vision',action='store_true');p.add_argument('--steps',type=int,default=20000);p.add_argument('--eval-every',type=int,default=2000);p.add_argument('--eval-count',type=int,default=50);p.add_argument('--run-name');a=p.parse_args()
    train(a.recovery,a.steps,a.eval_every,a.eval_count,a.run_name,a.vision)
