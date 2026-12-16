"""Single GPU ACT, episode splits, masked chunks, BF16 and held-out rollouts."""
import argparse,json,math,os,random,time
from collections import deque
from pathlib import Path
import numpy as np
import torch
from act_model import ACT
ROOT=Path(__file__).resolve().parent

def save_json(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');tmp.replace(path)

def load_data(limit=None):
    paths=sorted((ROOT/'data').glob('episode_*.npz'))
    if limit is not None:paths=paths[:limit]
    if len(paths)<20:raise RuntimeError('Need at least 20 accepted demonstrations')
    order=np.random.default_rng(20261124).permutation(len(paths))
    nval=max(5,len(paths)//7)
    splits={'train':order[nval:].tolist(),'validation':order[:nval].tolist()}
    episodes=[]
    for path in paths:
        with np.load(path) as d: episodes.append({k:d[k].copy() for k in d.files})
    return episodes,splits

def train(vision=False,steps=30000,batch=16,eval_every=2000,run_name=None,data_limit=None,eval_episodes=20):
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0);random.seed(0)
    torch.backends.cuda.matmul.allow_tf32=True
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required')
    device='cuda'; chunk=16
    run=ROOT/'runs'/(run_name or ('vision_act' if vision else 'state_act'));run.mkdir(parents=True,exist_ok=True)
    episodes,splits=load_data(data_limit)
    states=np.concatenate([episodes[i]['states'] for i in splits['train']])
    actions=np.concatenate([episodes[i]['actions'] for i in splits['train']])
    mean=states.mean(0);std=states.std(0).clip(.02)
    amean=actions.mean(0);astd=actions.std(0).clip(.1)
    stats=dict(mean=mean.tolist(),std=std.tolist(),action_mean=amean.tolist(),action_std=astd.tolist())
    cfg=dict(vision=vision,chunk_size=16,n_action_steps=2,batch_size=batch,use_amp='bf16',use_vae=False,lr=5e-5,backbone_lr=1e-5,steps=steps,eval_every=eval_every,seed=0,control_freq=20,split=splits,difficulty='translation curriculum',resnet_pretrained=vision)
    cfg.update(data_limit=data_limit,eval_episodes=eval_episodes)
    save_json(run/'config.json',cfg);save_json(run/'stats.json',stats)
    model=ACT(vision).cuda();params=[{'params':[p for n,p in model.named_parameters() if not n.startswith('backbone.')],'lr':5e-5}]
    if vision:params.append({'params':model.backbone.parameters(),'lr':1e-5})
    optimizer=torch.optim.AdamW(params,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:min(1.,(s+1)/300)*(.1+.9*.5*(1+math.cos(math.pi*s/steps))))
    rng=np.random.default_rng(0);best=-1;best_coverage=-1;best_l1=float('inf');start_step=0
    if (run/'latest.pt').exists():
        checkpoint=torch.load(run/'latest.pt',weights_only=False,map_location='cpu')
        if checkpoint['config']!=cfg:raise RuntimeError('Resume config differs')
        model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer']);scheduler.load_state_dict(checkpoint['scheduler'])
        start_step=checkpoint['step'];best=checkpoint['best'];rng.bit_generator.state=checkpoint['rng'];torch.set_rng_state(checkpoint['torch_rng']);torch.cuda.set_rng_state(checkpoint['cuda_rng'])
        best_coverage=checkpoint.get('best_coverage',-1);best_l1=checkpoint.get('best_l1',float('inf'))
    def sample(indices,size):
        ss=[];aa=[];mm=[];ii=[]
        for _ in range(size):
            e=episodes[int(rng.choice(indices))];t=int(rng.integers(len(e['actions'])));n=min(chunk,len(e['actions'])-t)
            target=np.zeros((chunk,2),np.float32);target[:n]=(e['actions'][t:t+n]-amean)/astd
            mask=np.arange(chunk)<n
            ss.append((e['states'][t]-mean)/std);aa.append(target);mm.append(mask)
            if vision:
                if len(e['images'])!=len(e['actions']):raise RuntimeError('RGB data missing')
                ii.append(e['images'][t].transpose(2,0,1))
        return [torch.as_tensor(np.asarray(x),device=device) for x in [ss,aa,mm]],torch.as_tensor(np.asarray(ii),device=device) if vision else None
    def checkpoint(step):
        obj=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),step=step,best=best,best_coverage=best_coverage,best_l1=best_l1,config=cfg,stats=stats,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        tmp=run/'latest.tmp';torch.save(obj,tmp);tmp.replace(run/'latest.pt')
        return obj
    started=time.monotonic();model.train();losses=[]
    for step in range(start_step+1,steps+1):
        if (ROOT/'STOP_REQUESTED').exists():
            checkpoint(step-1);save_json(run/'status.json',dict(status='stopped',step=step-1));return
        (s,a,mask),im=sample(splits['train'],batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model(s,im);loss=((pred-a).abs()*mask[:,:,None]).sum()/(mask.sum()*2)
        if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss at {step}')
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        if not torch.isfinite(grad):raise RuntimeError(f'Nonfinite gradient at {step}')
        optimizer.step();scheduler.step();losses.append(float(loss.detach()))
        if step%100==0 or step==1:
            elapsed=time.monotonic()-started
            row=dict(status='training',step=step,total_steps=steps,loss=float(np.mean(losses)),seconds=elapsed,steps_per_second=(step-start_step)/elapsed,gpu_allocated_gb=torch.cuda.memory_allocated()/1e9,gpu_peak_gb=torch.cuda.max_memory_allocated()/1e9)
            print(json.dumps(row),flush=True);save_json(run/'status.json',row)
            with (run/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            losses=[]
        if step%eval_every==0 or step==steps:
            model.eval();val=[]
            with torch.inference_mode():
                for _ in range(20):
                    (s,a,mask),im=sample(splits['validation'],batch)
                    with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(s,im)
                    val.append(float(((pred-a).abs()*mask[:,:,None]).sum()/(mask.sum()*2)))
            result=evaluate(model,stats,vision,seeds=range(900000,900000+eval_episodes))
            result.update(step=step,validation_l1=float(np.mean(val)))
            improved=(result['success_rate'],result['mean_max_coverage'],-result['validation_l1'])>(best,best_coverage,-best_l1)
            if improved:
                best=result['success_rate'];best_coverage=result['mean_max_coverage'];best_l1=result['validation_l1']
            obj=checkpoint(step)
            if improved:torch.save(obj,run/'best.pt')
            save_json(run/f'eval_{step:06d}.json',result);print(json.dumps(result),flush=True)
            model.train()
    save_json(run/'complete.json',dict(steps=steps,best_validation_success=best,best_validation_coverage=best_coverage,seconds=time.monotonic()-started))
    save_json(run/'status.json',dict(status='complete',step=steps,total_steps=steps,best_validation_success=best,best_validation_coverage=best_coverage))

@torch.inference_mode()
def evaluate(model,stats,vision=False,seeds=range(900000,900020)):
    from push_t_env import make_env
    env=make_env(vision);rows=[]
    for seed in seeds:
        env.reset_task(seed);queue=deque();metrics=[]
        for t in range(600):
            if not queue:
                state=(env.state_vector()-np.asarray(stats['mean']))/np.asarray(stats['std'])
                s=torch.tensor(state,dtype=torch.float32,device='cuda')[None]
                im=torch.tensor(env.sim.render(128,128,camera_name='birdview')[::-1].copy().transpose(2,0,1),device='cuda')[None] if vision else None
                with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(s,im)[0,:2].float().cpu().numpy()
                queue.extend(pred*np.asarray(stats['action_std'])+np.asarray(stats['action_mean']))
            env.move(np.clip(queue.popleft(),-1,1));metrics.append(env.metrics())
            if metrics[-1]['coverage']>=.95:break
        best=max(metrics,key=lambda m:m['coverage'])
        rows.append(dict(seed=seed,success=bool(best['coverage']>=.95),max_coverage=best['coverage'],final_coverage=metrics[-1]['coverage'],distance=metrics[-1]['distance'],angle=metrics[-1]['angle']))
    env.close()
    return dict(success_rate=float(np.mean([r['success'] for r in rows])),mean_max_coverage=float(np.mean([r['max_coverage'] for r in rows])),mean_distance=float(np.mean([r['distance'] for r in rows])),mean_angle=float(np.mean([r['angle'] for r in rows])),episodes=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--vision',action='store_true');p.add_argument('--steps',type=int,default=30000);p.add_argument('--batch',type=int,default=16);p.add_argument('--eval-every',type=int,default=2000);args=p.parse_args()
    train(args.vision,args.steps,args.batch,args.eval_every)
