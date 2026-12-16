"""100k-budget diffusion: legacy continuation and new precision-data training."""
import argparse,copy,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
import torch
from round2_common import ROOT,save_json
from round3_train import update_ema
from round4_data import R4,groups,from_legacy,minmax,Sampler
from round4_runtime import model,Policy,evaluate

def recipe(dataset):
    old=dataset=='original'
    return dict(name='legacy_diffusion_100k' if old else 'precision_diffusion_100k',dataset=dataset,normalization='MEAN_STD' if old else 'MIN_MAX',steps=100000,batch_size=64,lr=1e-4,ema_decay=.995,warmup=1000,weight_decay=.001,seed=24,fine_sampling_probability=0. if old else .5,eval_every=10000,eval_count=50,n_action_steps=8,horizon=16,n_obs_steps=2,start_step=20000 if old else 0,initial_checkpoint=str(ROOT/'round3/runs/diffusion_base/latest.pt') if old else None,clip_denoised=not old)

def train(cfg):
    run=R4/'runs'/cfg['name'];run.mkdir(parents=True,exist_ok=True)
    if (run/'complete.json').exists():return json.loads((run/'complete.json').read_text())
    cfg=dict(cfg);cfg['source_sha256']={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['round4_train.py','round4_data.py','round4_runtime.py','round3_models.py']}
    environment_sources=['push_t_env.py','assets/t_block.xml'] if cfg['dataset']=='original' else ['precision_env.py','round4/assets/t_precision.xml']
    cfg['environment_sha256']={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in environment_sources}
    manifest=ROOT/'round2/base/manifest.json' if cfg['dataset']=='original' else R4/'precision_data/complete.json'
    cfg['dataset_manifest_sha256']=hashlib.sha256(manifest.read_bytes()).hexdigest()
    if cfg['initial_checkpoint']:cfg['initial_sha256']=hashlib.sha256(Path(cfg['initial_checkpoint']).read_bytes()).hexdigest()
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text())!=cfg:raise RuntimeError('Immutable long-run recipe differs')
    save_json(run/'config.json',cfg)
    save_json(run/'status.json',dict(status='loading',pid=os.getpid(),step=cfg['start_step'],total_steps=cfg['steps']))
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed']);torch.backends.cuda.matmul.allow_tf32=True
    initial=torch.load(cfg['initial_checkpoint'],map_location='cpu',weights_only=False) if cfg['initial_checkpoint'] else None
    g=groups(cfg['dataset']);stats=from_legacy(initial['stats']) if initial else minmax(g);save_json(run/'stats.json',stats)
    net=model(cfg).cuda();ema=copy.deepcopy(net).eval()
    for p in ema.parameters():p.requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    sample=Sampler(g,stats,cfg['seed'],cfg['fine_sampling_probability'],cfg['batch_size']);val=Sampler(g,stats,cfg['seed'],0.,cfg['batch_size'],True)
    start=cfg['start_step'];best=(-1.,-1.,-float('inf'))
    ck=torch.load(run/'latest.pt',map_location='cpu',weights_only=False) if (run/'latest.pt').exists() else initial
    if ck:
        net.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['optimizer']);start=ck['step']
        sample.rng.bit_generator.state=ck['train_rng'];val.rng.bit_generator.state=ck['val_rng'];torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
        if (run/'latest.pt').exists():assert ck['config']==cfg;best=tuple(ck['best_key'])
        else:assert start==cfg['start_step']
    total=cfg['steps'];phase_start=cfg['start_step'];warm=min(cfg['warmup'],max(1,(total-phase_start)//2))
    def checkpoint(step,path='latest.pt'):
        obj=dict(config=cfg,stats=stats,model=net.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),step=step,best_key=best,train_rng=sample.rng.bit_generator.state,val_rng=val.rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        tmp=run/(path+'.tmp');torch.save(obj,tmp);tmp.replace(run/path)
    def validate(step):
        nonlocal best
        ema.eval();values=[]
        with torch.inference_mode(),torch.random.fork_rng(devices=[0]):
            torch.manual_seed(1900+step)
            for _ in range(20):
                s,a,m=[torch.as_tensor(x,device='cuda') for x in val.sample()]
                with torch.autocast('cuda',dtype=torch.bfloat16):loss=ema.loss(s,a,m)
                values.append(float(loss))
        checkpoint(step);folder=run/f'eval_{step:06d}';folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'checkpoint.pt').exists():
            try:os.link(run/'latest.pt',folder/'checkpoint.pt')
            except OSError:
                import shutil;shutil.copy2(run/'latest.pt',folder/'checkpoint.pt')
        save_json(run/'status.json',dict(status='evaluating',pid=os.getpid(),step=step,total_steps=total,target_scenes=cfg['eval_count']))
        seeds=list(range(900000,900000+cfg['eval_count'])) if cfg['dataset']=='original' else list(range(9100000,9100000+cfg['eval_count']))
        result=evaluate(Policy(run/'latest.pt'),seeds,folder);result.update(step=step,validation_loss=float(np.mean(values)))
        key=(result['success_rate'],result['mean_max_coverage'],-result['validation_loss'])
        if key>best:best=key;checkpoint(step,'best.pt')
        checkpoint(step);save_json(folder/'validation_complete.json',result)
        print(json.dumps({k:v for k,v in result.items() if k!='episodes'}),flush=True)
    completed=start;started=time.monotonic();losses=[]
    try:
        if start>phase_start and start%cfg['eval_every']==0 and not (run/f'eval_{start:06d}'/'validation_complete.json').exists():validate(start)
        net.train()
        for step in range(start+1,total+1):
            if (ROOT/'STOP_REQUESTED').exists():raise InterruptedError('Stop requested')
            phase=step-phase_start;ratio=max(0.,(phase-warm)/max(1,total-phase_start-warm));lr=cfg['lr']*min(1.,phase/warm)*.5*(1+math.cos(math.pi*min(ratio,1.)))
            for pg in opt.param_groups:pg['lr']=lr
            s,a,m=[torch.as_tensor(x,device='cuda') for x in sample.sample()];opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=net.loss(s,a,m)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite diffusion loss')
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if not torch.isfinite(grad):raise RuntimeError('Nonfinite diffusion gradient')
            opt.step();update_ema(ema,net,cfg['ema_decay']);completed=step;losses.append(float(loss.detach()))
            if step%100==0 or phase==1:
                row=dict(status='training',pid=os.getpid(),step=step,total_steps=total,loss=float(np.mean(losses)),preclip_grad_norm=float(grad),lr=lr,seconds=time.monotonic()-started,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9)
                save_json(run/'status.json',row)
                with (run/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True);losses=[]
            if step%cfg['eval_every']==0 or step==total:validate(step)
    except InterruptedError:
        checkpoint(completed);save_json(run/'status.json',dict(status='stopped',step=completed,total_steps=total));return None
    result=dict(steps=total,start_step=phase_start,best_validation_success=best[0],best_validation_coverage=best[1],seconds=time.monotonic()-started)
    save_json(run/'complete.json',result);save_json(run/'status.json',dict(status='complete',**result));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['original','precision'],default='original');p.add_argument('--smoke',action='store_true');a=p.parse_args();c=recipe(a.dataset)
    if a.smoke:c.update(name='smoke_'+a.dataset,steps=c['start_step']+2,eval_every=2,eval_count=1,batch_size=4)
    train(c)
