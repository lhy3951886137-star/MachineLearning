"""100k optimizer updates, effective batch 64, bf16, EMA, image-only state."""
import argparse,copy,hashlib,math,os,time
import numpy as np
import torch
from vision_io import ROOT,S2,atomic,save_json,read_json,stopped
from vision_data import Sampler,DATA
from vision_model import VisionDiffusion
from vision_runtime import Policy,evaluate
from round3_train import update_ema

def recipe(smoke=False):
    files=['vision_train.py','vision_model.py','vision_env.py','vision_data.py','vision_runtime.py','vision_io.py','precision_env.py','round4/assets/t_precision.xml','push_t_env.py','assets/t_block.xml','round3_models.py']
    return dict(steps=100000,micro_batch=16,accumulation=4,effective_batch=64,lr=1e-4,warmup=1000,weight_decay=.001,ema_decay=.995,eval_every=10000,eval_scenes=50,checkpoint_every=2000,seed=25,horizon=16,n_obs_steps=2,n_action_steps=4,ddpm_steps=100,ddim_steps=16,crop=[116,116],resolution=[128,128],keypoints=32,group_norm=True,separate_encoders=True,pretrained=None,bf16=True,policy_inputs=['robot_xy[2]','birdview','robot0_eye_in_hand'],privileged_inputs=[],source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},dataset_sha256='SMOKE_PARTIAL_EXPORT' if smoke else hashlib.sha256((DATA/'complete.json').read_bytes()).hexdigest())

def train(smoke=False):
    torch.set_num_threads(4);torch.manual_seed(25);torch.cuda.manual_seed_all(25);torch.backends.cuda.matmul.allow_tf32=True
    cfg=recipe(smoke);run=S2/'runs'/('smoke' if smoke else 'vision_diffusion');run.mkdir(parents=True,exist_ok=True)
    if smoke:cfg.update(steps=2,eval_every=2,eval_scenes=1,checkpoint_every=1)
    if (run/'complete.json').exists():return read_json(run/'complete.json')
    if (run/'config.json').exists() and read_json(run/'config.json')!=cfg:raise RuntimeError('Immutable vision recipe/source changed')
    save_json(run/'config.json',cfg);save_json(run/'status.json',dict(status='loading',pid=os.getpid(),step=0,total_steps=cfg['steps']))
    manifest=dict(episodes=[read_json(p) for p in sorted(DATA.glob('episode_*.json'))]) if smoke else read_json(DATA/'complete.json')
    if smoke:
        # Fixed subset of real exported trajectories, never a production completion marker.
        manifest['episodes']=[next(r for r in manifest['episodes'] if r['partition']==part) for part in ['train','validation']]
    sampler=Sampler(manifest);stats=sampler.stats;val=Sampler(manifest,stats,True,26);save_json(run/'stats.json',stats)
    net=VisionDiffusion().cuda();ema=copy.deepcopy(net).eval()
    for p in ema.parameters():p.requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']);start=0;best=(-1.,-1.,-float('inf'))
    if (run/'latest.pt').exists():
        ck=torch.load(run/'latest.pt',map_location='cpu',weights_only=False);assert ck['config']==cfg
        net.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['optimizer']);start=ck['step'];best=tuple(ck['best_key'])
        sampler.rng.bit_generator.state=ck['train_rng'];val.rng.bit_generator.state=ck['val_rng'];torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng']);del ck
    def checkpoint(step,path='latest.pt'):
        obj=dict(config=cfg,stats=stats,model=net.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),step=step,best_key=best,train_rng=sampler.rng.bit_generator.state,val_rng=val.rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        atomic(run/path,lambda tmp:torch.save(obj,tmp))
    def batch(source):return [torch.as_tensor(x,device='cuda') for x in source.sample(cfg['micro_batch'])]
    def validate(step):
        nonlocal best
        ema.eval();values=[]
        with torch.inference_mode(),torch.random.fork_rng(devices=[0]):
            torch.manual_seed(1900+step)
            for _ in range(10):
                xy,im,a,m=batch(val)
                with torch.autocast('cuda',dtype=torch.bfloat16):values.append(float(ema.loss(xy,im,a,m)))
        checkpoint(step);folder=run/f'eval_{step:06d}'
        save_json(run/'status.json',dict(status='evaluating',pid=os.getpid(),step=step,total_steps=cfg['steps'],target_scenes=cfg['eval_scenes']))
        with torch.random.fork_rng(devices=[0]):
            result=evaluate(Policy(net=ema,stats=stats),range(10100000,10100000+cfg['eval_scenes']),folder)
        result.update(step=step,validation_loss=float(np.mean(values)));key=(result['success_rate'],result['mean_max_coverage'],-result['validation_loss'])
        if key>best:best=key;checkpoint(step,'best.pt')
        checkpoint(step);save_json(folder/'validation_complete.json',result)
    completed=start;started=time.monotonic();losses=[]
    try:
        if start and start%cfg['eval_every']==0 and not (run/f'eval_{start:06d}/validation_complete.json').exists():validate(start)
        for step in range(start+1,cfg['steps']+1):
            stopped();net.train();ratio=max(0,(step-cfg['warmup'])/max(1,cfg['steps']-cfg['warmup']));lr=cfg['lr']*min(1,step/cfg['warmup'])*.5*(1+math.cos(math.pi*ratio))
            for pg in opt.param_groups:pg['lr']=lr
            opt.zero_grad(set_to_none=True);value=0.
            for _ in range(cfg['accumulation']):
                xy,im,a,m=batch(sampler)
                with torch.autocast('cuda',dtype=torch.bfloat16):loss=net.loss(xy,im,a,m)/cfg['accumulation']
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite vision loss')
                loss.backward();value+=float(loss.detach())
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if not torch.isfinite(grad):raise RuntimeError('Nonfinite vision gradient')
            opt.step();update_ema(ema,net,cfg['ema_decay']);completed=step;losses.append(value)
            if step%100==0 or step==start+1:
                row=dict(status='training',pid=os.getpid(),step=step,total_steps=cfg['steps'],loss=float(np.mean(losses)),lr=lr,seconds_since_resume=time.monotonic()-started,optimizer_steps_per_second=(step-start)/(time.monotonic()-started),peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,micro_batch=cfg['micro_batch'],effective_batch=cfg['effective_batch'])
                save_json(run/'status.json',row)
                with (run/'metrics.jsonl').open('a') as f:f.write(__import__('json').dumps(row)+'\n')
                print(row,flush=True);losses=[]
            if step%cfg['checkpoint_every']==0:checkpoint(step)
            if step%cfg['eval_every']==0 or step==cfg['steps']:validate(step)
    except InterruptedError:
        checkpoint(completed);save_json(run/'status.json',dict(status='stopped',step=completed));return None
    result=dict(steps=cfg['steps'],best_validation_success=best[0],best_validation_coverage=best[1],seconds=time.monotonic()-started)
    save_json(run/'complete.json',result);save_json(run/'status.json',dict(status='complete',**result));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args();train(args.smoke)
