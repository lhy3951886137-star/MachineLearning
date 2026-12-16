"""Controlled input ablations, then clean history ACT/CVAE with EMA."""
import argparse,copy,hashlib,json,math,time
from pathlib import Path
import numpy as np
import torch
from round2_common import ROOT,perturb,features as old_features,save_json
from round3_data import R3,load_groups,attach_context,statistics
from round3_models import build,act_forward
from round3_runtime import Policy,evaluate

def config(name,**changes):
    c=dict(name=name,algorithm='act',feature_mode='history',history=3,previous_action=True,state_dim=32,use_vae=True,kl_weight=.2,noise=False,consume_noise_rng=False,ema_decay=.995,dropout=.1,weight_decay=.001,lr=2e-5,warmup=1000,batch_size=64,steps=20000,eval_every=2000,eval_count=50,n_action_steps=4,chunk_size=16,temporal_ensemble=None,recovery=False,recovery_probability=.2,recovery_trim=160,terminal_probability=0.,safe_normalization_floor=True,seed=24,init_from=None)
    c.update(changes);return c

def ablation_config(name,mode='r2',noise=False):
    return config(name,feature_mode=mode,history=1,previous_action=False,state_dim=21,use_vae=False,kl_weight=0.,noise=noise,consume_noise_rng=True,ema_decay=0.,dropout=.2,lr=5e-5,warmup=200,batch_size=32,steps=6000,eval_every=3000,eval_count=20,n_action_steps=1,terminal_probability=.4,safe_normalization_floor=False)

class Sampler:
    def __init__(self,groups,cfg,stats,validation=False):
        self.groups=groups;self.cfg=cfg;self.stats=stats;self.validation=validation
        self.rng=np.random.default_rng(cfg['seed']+(999 if validation else 0))
    def sample(self):
        c=self.cfg;ss=[];aa=[];mm=[];raw=[];vel=[];keys=[]
        for _ in range(c['batch_size']):
            part='validation' if self.validation else 'train'
            pool=self.groups['base_'+part];extra=self.groups['recovery_'+part]
            if extra and self.rng.random()<c['recovery_probability']:pool=extra
            e=pool[int(self.rng.integers(len(pool)))];n=len(e['actions'])
            terminal=not self.validation and self.rng.random()<c['terminal_probability']
            t=int(self.rng.integers(max(0,n-max(60,n//4)) if terminal else 0,n));count=min(16,n-t)
            a=np.zeros((16,2),np.float32);a[:count]=e['actions'][t:t+count]
            aa.append(a);mm.append(np.arange(16)<count);ss.append(e['context'][t]);raw.append(e['states'][t]);vel.append(e['velocities'][t]);keys.append((e['source'],t))
        ss=np.asarray(ss,np.float32);raw=np.asarray(raw);vel=np.asarray(vel)
        if not self.validation and c['consume_noise_rng']:
            nr,nv=perturb(raw,vel,self.rng)
            if c['noise']:
                assert c['feature_mode']=='r2'
                ss=old_features(nr,nv)
        mean=np.asarray(self.stats['mean'],np.float32);std=np.asarray(self.stats['std'],np.float32)
        am=np.asarray(self.stats['action_mean'],np.float32);astd=np.asarray(self.stats['action_std'],np.float32)
        target=(np.asarray(aa)-am)/astd
        batch=[torch.tensor(x,device='cuda') for x in [(ss-mean)/std,target,np.asarray(mm)]]
        fingerprint=hashlib.sha256(json.dumps(keys).encode()).hexdigest()
        return (*batch,fingerprint)

def update_ema(ema,model,decay):
    with torch.no_grad():
        for e,p in zip(ema.parameters(),model.parameters()):e.lerp_(p,1-decay)
        for e,p in zip(ema.buffers(),model.buffers()):e.copy_(p)

def train(cfg):
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32=True
    run=R3/'runs'/cfg['name'];run.mkdir(parents=True,exist_ok=True)
    if (run/'complete.json').exists():return json.loads((run/'complete.json').read_text())
    cfg=dict(cfg);cfg['source_sha256']={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['round3_train.py','round3_data.py','round3_models.py','round3_runtime.py']}
    if cfg['init_from']:cfg['init_sha256']=hashlib.sha256(Path(cfg['init_from']).read_bytes()).hexdigest()
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text())!=cfg:raise RuntimeError('Frozen run config changed')
    save_json(run/'config.json',cfg)
    groups=load_groups(cfg['recovery'],cfg['recovery_trim']);attach_context(groups,cfg['feature_mode'],cfg['history'],cfg['previous_action'])
    initial=torch.load(cfg['init_from'],map_location='cpu',weights_only=False) if cfg['init_from'] else None
    if initial:
        assert all(initial['config'][k]==cfg[k] for k in ['algorithm','state_dim','history','use_vae'])
    stats=initial['stats'] if initial else statistics(groups,cfg['feature_mode'],cfg['history'],cfg['previous_action'],cfg['safe_normalization_floor']);save_json(run/'stats.json',stats)
    assert len(stats['mean'])==cfg['state_dim']
    model=build(cfg).cuda()
    if initial:model.load_state_dict(initial['ema'])
    ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    total=cfg['steps'];warm=min(cfg['warmup'],max(1,total//2))
    schedule=lambda s:min(1.,(s+1)/warm)*.5*(1+math.cos(math.pi*min(max(s-warm,0)/max(1,total-warm),1)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,schedule)
    sampler=Sampler(groups,cfg,stats);vsampler=Sampler(groups,cfg,stats,True)
    best=(-1.,-1.,-float('inf'));start=0;completed=0
    if (run/'latest.pt').exists():
        ck=torch.load(run/'latest.pt',map_location='cpu',weights_only=False);assert ck['config']==cfg
        model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler'])
        start=ck['step'];completed=start;best=tuple(ck['best_key']);sampler.rng.bit_generator.state=ck['train_rng'];vsampler.rng.bit_generator.state=ck['val_rng'];torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
    def checkpoint(step,name='latest.pt'):
        ck=dict(config=cfg,stats=stats,model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),step=step,best_key=best,train_rng=sampler.rng.bit_generator.state,val_rng=vsampler.rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        temp=run/(name+'.tmp');torch.save(ck,temp);temp.replace(run/name)
    def validate(step):
        nonlocal best
        ema.eval();values=[]
        with torch.inference_mode(),torch.random.fork_rng(devices=[0]):
            torch.manual_seed(1900+step)
            for _ in range(20):
                s,a,mask,_=vsampler.sample()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    if cfg['algorithm']=='diffusion':value=ema.loss(s,a,mask)
                    else:
                        pred=act_forward(ema,cfg,s)[0];value=((pred-a).abs()*mask[...,None]).sum()/(mask.sum()*2)
                values.append(float(value))
        checkpoint(step)
        save_json(run/'status.json',dict(status='evaluating',step=step,total_steps=total,weight_kind='ema' if cfg['ema_decay'] else 'raw',target_scenes=cfg['eval_count']))
        policy=Policy(run/'latest.pt')
        result=evaluate(policy,list(range(900000,900000+cfg['eval_count'])),run/f'eval_{step:06d}',trace_failures=True)
        result.update(step=step,validation_loss=float(np.mean(values)),weight_kind='ema' if cfg['ema_decay'] else 'raw')
        key=(result['success_rate'],result['mean_max_coverage'],-result['validation_loss'])
        if key>best:best=key;checkpoint(step,'best.pt')
        checkpoint(step);save_json(run/f'eval_{step:06d}'/'validation_complete.json',result)
        print(json.dumps({k:v for k,v in result.items() if k!='episodes'}),flush=True)
        del policy
    started=time.monotonic();acc=[];sample_hashes=[]
    try:
        if start and start%cfg['eval_every']==0 and not (run/f'eval_{start:06d}'/'validation_complete.json').exists():validate(start)
        model.train()
        for step in range(start+1,total+1):
            if (ROOT/'STOP_REQUESTED').exists():raise InterruptedError('Stop requested')
            s,a,mask,batch_hash=sampler.sample();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if cfg['algorithm']=='diffusion':recon=model.loss(s,a,mask);kl=s.new_zeros(());diag={}
                else:
                    pred,kl,diag=act_forward(model,cfg,s,a,mask);recon=((pred-a).abs()*mask[...,None]).sum()/(mask.sum()*2)
                loss=recon+cfg['kl_weight']*kl
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(grad):raise RuntimeError('Nonfinite gradient')
            opt.step();scheduler.step();update_ema(ema,model,cfg['ema_decay']);completed=step
            acc.append([float(loss.detach()),float(recon.detach()),float(kl.detach()),float(grad)])
            if step<=5:sample_hashes.append(batch_hash);save_json(run/'first_batches.json',sample_hashes)
            if step%100==0 or step==1:
                av=np.mean(acc,0);row=dict(status='training',step=step,total_steps=total,loss=float(av[0]),reconstruction=float(av[1]),kl=float(av[2]),preclip_grad_norm=float(av[3]),lr=opt.param_groups[0]['lr'],seconds=time.monotonic()-started,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,**{k:float(v) for k,v in diag.items()})
                save_json(run/'status.json',row)
                with (run/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True);acc=[]
            if step%cfg['eval_every']==0 or step==total:validate(step)
    except InterruptedError:
        checkpoint(completed);save_json(run/'status.json',dict(status='stopped',step=completed,total_steps=total));return None
    result=dict(steps=total,best_validation_success=best[0],best_validation_coverage=best[1],seconds=time.monotonic()-started)
    save_json(run/'complete.json',result);save_json(run/'status.json',dict(status='complete',**result))
    del model,ema,opt;torch.cuda.empty_cache();return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--diffusion',action='store_true');p.add_argument('--name',default='smoke_act');a=p.parse_args()
    c=config(a.name)
    if a.diffusion:c.update(algorithm='diffusion',history=2,previous_action=False,state_dim=20,use_vae=False,kl_weight=0.,n_action_steps=8,lr=1e-4)
    if a.smoke:c.update(steps=2,eval_every=2,eval_count=1,batch_size=4)
    train(c)
