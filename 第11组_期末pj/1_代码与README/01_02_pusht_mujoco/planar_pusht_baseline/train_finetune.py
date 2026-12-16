"""One registered matched arm at a time, same frozen D1 initialization."""
import argparse
import copy
import hashlib
import json
import os
import random
import shutil
import time
import numpy as np
import torch
from diffusers.optimization import get_scheduler
from dp_common import ROOT, initialize, load_dp, read, save, sha
from diffusion_policy.model.diffusion.ema_model import EMAModel
from evaluate_dp import evaluate
from finetune_data import OriginalMasked, RecoveryMasked, PairedBatches, collate
from finetune_model import ensure_finetune, masked_rgb_loss, normalizer_sha


def atomic_torch(path,value):
    temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)


def cpu_state(model):return {k:v.detach().cpu() for k,v in model.state_dict().items()}


def cuda_batch(batch):
    return dict(obs={k:v.cuda(non_blocking=True) for k,v in batch['obs'].items()},
                action=batch['action'].cuda(non_blocking=True),action_valid=batch['action_valid'].cuda(non_blocking=True))


def train(arm):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='4'
    initialize(42);spec=ensure_finetune();settings=spec['training'];label=spec['labels'][arm]
    assert read(ROOT/'artifacts/finetune_interface_audit.json')['status']=='PASS'
    folder=ROOT/'runs'/label;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'train_complete.json').exists():return
    original=OriginalMasked('train');recovery=RecoveryMasked();validation=OriginalMasked('validation')
    batches=PairedBatches(original,recovery,arm)
    model,cfg=load_dp(spec['parent']['checkpoint']);model.train()
    from omegaconf import OmegaConf
    config=OmegaConf.to_container(cfg,resolve=True)
    assert normalizer_sha(model)==spec['normalizer_sha256']
    ema_model=copy.deepcopy(model);ema=EMAModel(ema_model,power=settings['EMA_power'])
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=settings['lr'],
        betas=tuple(settings['betas']),eps=settings['eps'],weight_decay=settings['weight_decay'])
    scheduler=get_scheduler('cosine',optimizer,num_warmup_steps=settings['warmup_updates'],num_training_steps=settings['updates'])
    parent=read(ROOT/'runs/D1_rgb_cnn_s42/best_validation.json')
    best=parent['max_coverage'];best_step=0;best_sha=spec['parent']['checkpoint_sha256'];step=0;started=time.time()
    common_first100=[]
    save(folder/'config.json',dict(arm=arm,protocol_sha256=sha(ROOT/'artifacts/finetune_protocol.json'),
        source_parent=spec['parent'],training=settings,sampling=spec['sampling'],normalizer_sha256=spec['normalizer_sha256']))
    if (folder/'latest.pt').exists():
        checkpoint=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
        assert checkpoint['protocol_sha256']==sha(ROOT/'artifacts/finetune_protocol.json')
        assert sha(folder/'best.pt')==checkpoint['best_sha'],'Checkpoint/best journal disagreement: preserve and inspect'
        model.load_state_dict(checkpoint['model']);ema_model.load_state_dict(checkpoint['ema_model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        for state in optimizer.state.values():
            for key,value in state.items():
                if torch.is_tensor(value) and key!='step':state[key]=value.cuda()
        scheduler.load_state_dict(checkpoint['scheduler']);step=checkpoint['step'];ema.optimization_step=step
        best=checkpoint['best'];best_step=checkpoint['best_step'];best_sha=checkpoint['best_sha']
        batches.restore(checkpoint['sampler_state']);common_first100=checkpoint['common_first100']
        torch.set_rng_state(checkpoint['torch_rng']);torch.cuda.set_rng_state(checkpoint['cuda_rng'])
        np.random.set_state(checkpoint['numpy_rng']);random.setstate(checkpoint['python_rng']);del checkpoint
    else:
        assert not (folder/'best.pt').exists(),'Existing partial run requires explicit provenance review'
        shutil.copy2(spec['parent']['checkpoint'],folder/'best.pt')
        baseline=dict(parent);baseline.update(step=0,epoch=0,source_parent_epoch=500,reused_parent_development=True,
            checkpoint_sha256=best_sha,best_step=0,best_max_coverage=best,arm=arm)
        save(folder/'best_validation.json',baseline);save(folder/'validation.json',baseline)
    while step<settings['updates']:
        batch,meta=batches.next();batch=cuda_batch(batch)
        if step<100:common_first100.append(meta['common_original_indices'])
        optimizer.zero_grad(set_to_none=True)
        values=masked_rgb_loss(model,batch);loss=values.mean();assert torch.isfinite(loss),f'Nonfinite loss at {step}'
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),settings['gradient_norm_clip'])
        assert torch.isfinite(norm),f'Nonfinite gradient norm at {step}'
        optimizer.step();scheduler.step();ema.step(model);step+=1
        if step%100==0:
            assert normalizer_sha(model)==spec['normalizer_sha256'] and normalizer_sha(ema_model)==spec['normalizer_sha256']
        if step%20==0 or step in [1,settings['updates']]:
            progress=dict(step=step,total_steps=settings['updates'],loss=float(loss.detach()),
                noise_MSE_common_original=float(values[:32].detach().mean()),noise_MSE_second_half=float(values[32:].detach().mean()),
                second_half_source='original' if arm=='D1C' else 'continuous_expert_recovery',
                original_sample_draws=step*(64 if arm=='D1C' else 32),recovery_sample_draws=step*(0 if arm=='D1C' else 32),
                original_equivalent_epochs=step*(64 if arm=='D1C' else 32)/len(original),
                lr=float(scheduler.get_last_lr()[0]),best_development_max_coverage=best,best_step=best_step,
                elapsed_seconds=time.time()-started,updated_unix=time.time(),physical_gpu=4,arm=arm,
                model=label,training_seed=42,loss_type='per_sequence_valid_action_masked_epsilon_MSE')
            save(folder/'progress.json',progress);print(progress,flush=True)
        if step%settings['validation_every']==0:
            model.eval();ema_model.eval();offline=[]
            with torch.inference_mode():
                for start in range(0,len(validation),64):
                    batch=cuda_batch(collate([validation[i] for i in range(start,min(len(validation),start+64))]))
                    value=masked_rgb_loss(ema_model,batch);assert torch.isfinite(value).all();offline.extend(value.cpu().tolist())
            save(folder/'offline_validation.json',dict(step=step,episodes=21,masked_noise_MSE=float(np.mean(offline))))
            evaluated=folder/'evaluated.pt'
            atomic_torch(evaluated,dict(config=config,ema_model=cpu_state(ema_model),step=step,epoch=0,arm=arm))
            digest=sha(evaluated);output=ROOT/'outputs'/arm/'development'/f'step_{step:05d}'
            summary=evaluate(ema_model,read(ROOT/'artifacts/protocol.json')['development_seeds'],output,
                             record=False,checkpoint_sha=digest)
            if summary['max_coverage']>best:
                best=summary['max_coverage'];best_step=step;best_sha=digest
                shutil.copy2(evaluated,folder/'best.pt')
                save(folder/'best_validation.json',dict(**summary,step=step,epoch=0,arm=arm,
                    checkpoint_sha256=digest,reused_parent_development=False))
            save(folder/'validation.json',dict(**summary,step=step,epoch=0,arm=arm,checkpoint_sha256=digest,
                best_step=best_step,best_max_coverage=best,reused_parent_development=False))
            ema_model.kwargs.pop('generator',None);model.train();ema_model.train()
        if step%settings['checkpoint_every']==0 or step==settings['updates']:
            atomic_torch(folder/'latest.pt',dict(config=config,model=cpu_state(model),ema_model=cpu_state(ema_model),
                optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),step=step,best=best,best_step=best_step,best_sha=best_sha,
                sampler_state=batches.state(),common_first100=common_first100,torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
                protocol_sha256=sha(ROOT/'artifacts/finetune_protocol.json')))
    save(folder/'sampling_audit.json',dict(common_first100_sha256=hashlib.sha256(json.dumps(common_first100).encode()).hexdigest(),
        original_draws=step*(64 if arm=='D1C' else 32),recovery_draws=step*(0 if arm=='D1C' else 32),quality_parent_data_used=False))
    save(folder/'train_complete.json',dict(status='complete',steps=step,total_steps=settings['updates'],arm=arm,
        source_parent_sha256=spec['parent']['checkpoint_sha256'],best_step=best_step,best_max_coverage=best,
        best_checkpoint_sha256=sha(folder/'best.pt'),selected_parent_unchanged=best_step==0,
        normalizer_sha256=normalizer_sha(ema_model),training_seed=42,final_test_used=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['D1C','D2'],required=True)
    train(parser.parse_args().arm)
