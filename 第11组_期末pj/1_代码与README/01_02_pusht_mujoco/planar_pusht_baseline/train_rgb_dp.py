"""One standard, from-scratch official CNN+U-Net run, original train164 only."""
import copy
import math
import os
import random
import time
import numpy as np
import torch
from omegaconf import OmegaConf
from diffusers.optimization import get_scheduler
from dp_common import ROOT,BASE,construct_policy,initialize,read,save,sha
from diffusion_policy.model.diffusion.ema_model import EMAModel
from dp_data import Sequences
from evaluate_dp import evaluate


def atomic_torch(path,value):
    tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)


def cpu_state(model):
    return {k:v.detach().cpu() for k,v in model.state_dict().items()}


def train():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ['4','7']
    initialize(42)
    spec=read(ROOT/'artifacts/protocol.json')
    assert read(ROOT/'artifacts/stage0_decision.json')['accepted']
    assert read(ROOT/'artifacts/interface_audit.json')['status']=='PASS'
    assert sha(BASE/'artifacts/split.json')==spec['original_split_sha256']
    folder=ROOT/'runs/D1_rgb_cnn_s42';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'train_complete.json').exists():return
    dataset=Sequences('train');val=Sequences('validation')
    loader=torch.utils.data.DataLoader(dataset,batch_size=64,shuffle=True,num_workers=4,pin_memory=True,persistent_workers=True)
    vloader=torch.utils.data.DataLoader(val,batch_size=64,shuffle=False,num_workers=2,pin_memory=True,persistent_workers=True)
    model,cfg=construct_policy();model.set_normalizer(dataset.normalizer());model=model.cuda().float().train()
    ema_model=copy.deepcopy(model);ema=EMAModel(ema_model,power=.75)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,betas=(.95,.999),eps=1e-8,weight_decay=1e-6)
    epochs=int(spec['stage1']['epochs']);total_steps=len(loader)*epochs
    scheduler=get_scheduler('cosine',optimizer,num_warmup_steps=500,num_training_steps=total_steps)
    step=0;epoch0=0;best=-1.;best_epoch=None;started=time.time()
    config=OmegaConf.to_container(cfg,resolve=True)
    config['task']['dataset'].update(max_train_episodes=164,val_ratio=21/206)
    save(folder/'config.json',dict(official_policy=config['policy'],training=spec['stage1'],total_steps=total_steps,
                                  train_only_normalization=True,training_window_count=len(dataset),validation_window_count=len(val)))
    if (folder/'latest.pt').exists():
        c=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(c['model']);ema_model.load_state_dict(c['ema_model']);optimizer.load_state_dict(c['optimizer'])
        # Explicitly migrate optimizer tensors after a CPU map_location load.
        for state in optimizer.state.values():
            for k,v in state.items():
                if torch.is_tensor(v) and k!='step':state[k]=v.cuda()
        scheduler.load_state_dict(c['scheduler']);step=c['step'];epoch0=c['epoch'];best=c['best'];best_epoch=c['best_epoch'];ema.optimization_step=step
        torch.set_rng_state(c['torch_rng']);np.random.set_state(c['numpy_rng']);random.setstate(c['python_rng']);torch.cuda.set_rng_state(c['cuda_rng'])
        del c
    for epoch in range(epoch0,epochs):
        model.train()
        for batch in loader:
            batch={'obs':{k:v.cuda(non_blocking=True) for k,v in batch['obs'].items()},'action':batch['action'].cuda(non_blocking=True)}
            optimizer.zero_grad(set_to_none=True)
            loss=model.compute_loss(batch)
            assert torch.isfinite(loss),f'Nonfinite loss at {step}'
            loss.backward()
            if step%100==0:
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()),f'Nonfinite gradient at {step}'
            optimizer.step();scheduler.step();ema.step(model);step+=1
            if step%20==0 or step==1:
                progress=dict(step=step,total_steps=total_steps,epoch=epoch+1,total_epochs=epochs,loss=float(loss.detach()),
                              lr=float(scheduler.get_last_lr()[0]),elapsed_seconds=time.time()-started,updated_unix=time.time(),
                              physical_gpu=int(os.environ['CUDA_VISIBLE_DEVICES']),best_development_max_coverage=best if best>=0 else None,
                              best_epoch=best_epoch,training_seed=42,model='D1_standard_RGB_CNN_DP')
                save(folder/'progress.json',progress)
                print(progress,flush=True)
        # Official noise-prediction validation is independent of environment rollouts.
        model.eval();values=[]
        with torch.inference_mode():
            for batch in vloader:
                batch={'obs':{k:v.cuda(non_blocking=True) for k,v in batch['obs'].items()},'action':batch['action'].cuda(non_blocking=True)}
                value=ema_model.compute_loss(batch);assert torch.isfinite(value);values.append((float(value),len(batch['action'])))
        val_loss=sum(x*n for x,n in values)/sum(n for _,n in values)
        save(folder/'offline_validation.json',dict(epoch=epoch+1,step=step,noise_prediction_mse=val_loss,episodes=21))
        if (epoch+1)%50==0 or epoch+1==epochs:
            output=ROOT/'outputs/D1/development'/f'epoch_{epoch+1:04d}'
            # Record the exact EMA hash that produced each rollout, before overwriting a checkpoint.
            evaluated=folder/'evaluated.pt'
            atomic_torch(evaluated,dict(config=config,ema_model=cpu_state(ema_model),epoch=epoch+1,step=step))
            digest=sha(evaluated)
            summary=evaluate(ema_model,spec['development_seeds'],output,record=False,checkpoint_sha=digest)
            if summary['max_coverage']>best:
                best=summary['max_coverage'];best_epoch=epoch+1
                import shutil
                shutil.copy2(evaluated,folder/'best.pt')
                save(folder/'best_validation.json',dict(**summary,epoch=epoch+1,step=step,checkpoint_sha256=digest))
            save(folder/'validation.json',dict(**summary,epoch=epoch+1,step=step,best_max_coverage=best,best_epoch=best_epoch,checkpoint_sha256=digest))
            ema_model.kwargs.pop('generator',None)
        if (epoch+1)%10==0 or epoch+1==epochs:
            atomic_torch(folder/'latest.pt',dict(config=config,model=cpu_state(model),ema_model=cpu_state(ema_model),
                 optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch+1,step=step,best=best,best_epoch=best_epoch,
                 torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate()))
        model.train()
    save(folder/'train_complete.json',dict(status='complete',steps=step,total_steps=total_steps,epochs=epochs,best_max_coverage=best,best_epoch=best_epoch,
         best_checkpoint_sha256=sha(folder/'best.pt'),training_seed=42,train_episodes=164,final_test_used=False))


if __name__=='__main__':train()
