"""One estimator, then one frozen-prediction-conditioned Diffusion pilot."""
import argparse
import copy
import os
import random
import time
import numpy as np
import torch
from diffusers.optimization import get_scheduler
from dp_common import ROOT,Replay,read,save,sha,initialize
from diffusion_policy.model.diffusion.ema_model import EMAModel
from geometry_model import (KeypointCNN,KeypointFrames,KeypointSequences,construct_core,
                            PredictedKeypointPolicy,load_predictor,ensure_sources)
from train_rgb_dp import atomic_torch,cpu_state
from evaluate_dp import evaluate


def loader(dataset,batch,shuffle,workers=4):
    return torch.utils.data.DataLoader(dataset,batch_size=batch,shuffle=shuffle,num_workers=workers,
        pin_memory=True,persistent_workers=True)


def rng_state():
    return dict(torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                numpy_rng=np.random.get_state(),python_rng=random.getstate())


def restore_rng(c):
    torch.set_rng_state(c['torch_rng']);torch.cuda.set_rng_state(c['cuda_rng'])
    np.random.set_state(c['numpy_rng']);random.setstate(c['python_rng'])


def migrate(optimizer):
    for state in optimizer.state.values():
        for k,v in state.items():
            if torch.is_tensor(v) and k!='step':state[k]=v.cuda()


@torch.inference_mode()
def validate_predictor(model,batches):
    model.eval();errors=[]
    for image,labels in batches:
        e=torch.linalg.vector_norm(model(image.cuda(non_blocking=True))-labels.cuda(non_blocking=True),dim=-1)
        assert torch.isfinite(e).all();errors.append(e.cpu().numpy())
    error=np.concatenate(errors)
    return dict(mean_world_px=float(error.mean()),p95_world_px=float(np.quantile(error,.95)),
                median_world_px=float(np.median(error)),per_keypoint_mean_world_px=error.mean(0).tolist(),frames=len(error),episodes=21)


def train_predictor(spec):
    cfg=spec['predictor'];folder=ROOT/'runs'/cfg['label'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'train_complete.json').exists():return
    train=KeypointFrames('train');val=KeypointFrames('validation')
    batches=loader(train,cfg['batch_size'],True);vbatches=loader(val,64,False,2)
    model=KeypointCNN().cuda().float()
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    total=len(batches)*cfg['epochs'];scheduler=get_scheduler('cosine',optimizer,num_warmup_steps=100,num_training_steps=total)
    step=0;epoch0=0;best=float('inf');best_epoch=None;started=time.time();best_stats=None
    save(folder/'config.json',dict(**cfg,total_steps=total,train_frames=len(train),validation_frames=len(val),external_weights=False))
    if (folder/'latest.pt').exists():
        c=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(c['model']);optimizer.load_state_dict(c['optimizer']);migrate(optimizer);scheduler.load_state_dict(c['scheduler'])
        step=c['step'];epoch0=c['epoch'];best=c['best'];best_epoch=c['best_epoch'];restore_rng(c);del c
    for epoch in range(epoch0,cfg['epochs']):
        model.train()
        for image,labels in batches:
            image=image.cuda(non_blocking=True);labels=labels.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True);loss=model.loss(image,labels)
            assert torch.isfinite(loss),f'Nonfinite keypoint loss at step{step}'
            loss.backward()
            if step%100==0:assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step();scheduler.step();step+=1
            if step%20==0 or step==1 or step==total:
                progress=dict(step=step,total_steps=total,epoch=epoch+1,total_epochs=cfg['epochs'],loss=float(loss.detach()),
                    lr=scheduler.get_last_lr()[0],best_validation_mean_world_px=best if np.isfinite(best) else None,
                    best_epoch=best_epoch,elapsed_seconds=time.time()-started,updated_unix=time.time(),
                    physical_gpu=int(os.environ['CUDA_VISIBLE_DEVICES']),model='D3_visual_keypoint_estimator',training_seed=42)
                save(folder/'progress.json',progress);print(progress,flush=True)
        stats=validate_predictor(model,vbatches)
        if stats['mean_world_px']<best:
            best=stats['mean_world_px'];best_epoch=epoch+1
            atomic_torch(folder/'best.pt',dict(model=cpu_state(model),epoch=epoch+1,step=step,config=cfg))
            best_stats=dict(**stats,epoch=epoch+1,step=step,checkpoint_sha256=sha(folder/'best.pt'))
            save(folder/'best_validation.json',best_stats)
        save(folder/'validation.json',dict(**stats,epoch=epoch+1,step=step,best_mean_world_px=best,best_epoch=best_epoch))
        if (epoch+1)%5==0 or epoch+1==cfg['epochs']:
            atomic_torch(folder/'latest.pt',dict(model=cpu_state(model),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                epoch=epoch+1,step=step,best=best,best_epoch=best_epoch,**rng_state()))
    best_stats=read(folder/'best_validation.json');gate=cfg['validation_gate']
    accepted=best_stats['mean_world_px']<=gate['mean_world_px_max'] and best_stats['p95_world_px']<=gate['p95_world_px_max']
    save(folder/'train_complete.json',dict(status='complete',steps=step,total_steps=total,epochs=cfg['epochs'],accepted=accepted,
        best_validation=best_stats,thresholds=gate,final_test_used=False))


@torch.no_grad()
def prepare_features(spec):
    cfg=spec['predictor'];folder=ROOT/'runs'/cfg['label'];complete=read(folder/'train_complete.json')
    assert complete['accepted'],'Keypoint localization gate failed; no Diffusion training allowed'
    digest=sha(folder/'best.pt');assert digest==complete['best_validation']['checkpoint_sha256']
    predictor=load_predictor(folder/'best.pt','cuda');replay=Replay()
    cache=ROOT/'geometry/predicted_features.npy';meta=ROOT/'geometry/predicted_features_manifest.json'
    if meta.exists():
        m=read(meta);assert m['predictor_sha256']==digest and m['feature_cache_sha256']==sha(cache)
    else:
        x=np.lib.format.open_memmap(cache,mode='w+',dtype=np.float32,shape=(len(replay.states),20));x[:]=np.nan
        for part in ['train','validation']:
            ids=replay.frames(replay.split['episodes'][part])
            for start in range(0,len(ids),64):
                f=ids[start:start+64]
                image=torch.from_numpy(np.asarray(replay.images[f]).transpose(0,3,1,2).copy()).cuda().float()/255
                predicted=predictor(image).reshape(len(f),18).cpu().numpy()
                x[f]=np.concatenate([predicted,np.asarray(replay.states[f,:2])],-1)
                if start%1024==0:save(ROOT/'geometry/feature_progress.json',dict(partition=part,completed=min(start+len(f),len(ids)),total=len(ids),updated_unix=time.time()))
        x.flush();del x
        save(meta,dict(predictor_sha256=digest,feature_cache_sha256=sha(cache),shape=[len(replay.states),20],
            inputs=['RGB','pusher_xy'],partitions=['train','validation'],test_rows='NaN; not computed',
            features='CNN-predicted9xy then measured pusher2xy; no truth keypoints',final_test_used=False))
    save(ROOT/'geometry/frozen_predictor.json',dict(checkpoint=str(folder/'best.pt'),checkpoint_sha256=digest,
        validation=complete['best_validation'],accepted=True,external_weights=False))
    # Check the actual deployment wrapper, normalizer and 1:9 extraction before D3 training.
    with torch.enable_grad():
        ds=KeypointSequences('train');core=construct_core();core.set_normalizer(ds.normalizer());core=core.cuda().float()
        batch=next(iter(loader(ds,2,False,1)));batch={k:v.cuda() for k,v in batch.items()}
        loss=core.compute_loss(batch);assert torch.isfinite(loss);loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in core.parameters())
        core.zero_grad(set_to_none=True)
    core.eval();wrapper=PredictedKeypointPolicy(predictor,core).eval()
    frames=ds.frame_indices(0)[:2]
    image=torch.from_numpy(np.asarray(replay.images[frames]).transpose(0,3,1,2).copy()).cuda().float()/255
    pusher=torch.from_numpy(np.asarray(replay.states[frames,:2]).copy()).cuda()
    obs=dict(image=image[None],agent_pos=pusher[None])
    feature=wrapper.features(obs);expected=torch.from_numpy(np.asarray(ds.features[frames]).copy()).cuda()[None]
    err=float((feature-expected).abs().max());assert err<.01,err
    wrapper.kwargs['generator']=torch.Generator(device='cuda').manual_seed(20261104)
    output=wrapper.predict_action(obs)
    assert output['action'].shape==(1,8,2) and torch.isfinite(output['action']).all()
    assert torch.equal(output['action'],output['action_pred'][:,1:9])
    normalized=core.normalizer['action'];a=batch['action'];roundtrip=float((normalized.unnormalize(normalized.normalize(a))-a).abs().max())
    assert roundtrip<.0001
    assert np.isnan(np.asarray(ds.features[replay.frames(replay.split['episodes']['test'])])).all()
    save(ROOT/'artifacts/D3_diffusion_interface_audit.json',dict(status='PASS',online_vs_cache_max_world_px=err,
        action_normalizer_roundtrip_world_px=roundtrip,first_action_index=1,prediction_horizon=16,execute_steps=8,
        ddpm_steps=100,training_padding_masked=True,finite_loss_and_gradients=True,optimizer_steps_in_audit=0,
        feature_cache_sha256=sha(cache),predictor_sha256=digest,sealed_test_features_not_computed=True,
        normalization_fit='train164 predicted features and original actions only',final_test_used=False))


def train_diffusion(spec):
    assert read(ROOT/'artifacts/D3_diffusion_interface_audit.json')['status']=='PASS'
    frozen=read(ROOT/'geometry/frozen_predictor.json');assert sha(frozen['checkpoint'])==frozen['checkpoint_sha256']
    cfg=spec['diffusion'];folder=ROOT/'runs'/cfg['label'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'train_complete.json').exists():return
    train=KeypointSequences('train');val=KeypointSequences('validation')
    batches=loader(train,64,True);vbatches=loader(val,64,False,2)
    core=construct_core();core.set_normalizer(train.normalizer());core=core.cuda().float()
    average=copy.deepcopy(core);ema=EMAModel(average,power=.75)
    optimizer=torch.optim.AdamW(core.parameters(),lr=.0001,betas=(.95,.999),weight_decay=.000001)
    total=len(batches)*cfg['epochs'];scheduler=get_scheduler('cosine',optimizer,num_warmup_steps=500,num_training_steps=total)
    step=0;epoch0=0;best=-1.;best_epoch=None;started=time.time()
    save(folder/'config.json',dict(**cfg,total_steps=total,predictor_sha256=frozen['checkpoint_sha256'],
        source_manifest_sha256=sha(ROOT/'artifacts/geometry_source_manifest.json'),train_windows=len(train),validation_windows=len(val)))
    if (folder/'latest.pt').exists():
        c=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
        core.load_state_dict(c['model']);average.load_state_dict(c['ema_model']);optimizer.load_state_dict(c['optimizer']);migrate(optimizer)
        scheduler.load_state_dict(c['scheduler']);step=c['step'];epoch0=c['epoch'];best=c['best'];best_epoch=c['best_epoch']
        ema.optimization_step=step;restore_rng(c);del c
    predictor=load_predictor(frozen['checkpoint'],'cuda')
    for epoch in range(epoch0,cfg['epochs']):
        core.train()
        for batch in batches:
            batch={k:v.cuda(non_blocking=True) for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True);loss=core.compute_loss(batch)
            assert torch.isfinite(loss),f'Nonfinite D3 loss step{step}'
            loss.backward()
            if step%100==0:assert all(p.grad is None or torch.isfinite(p.grad).all() for p in core.parameters())
            optimizer.step();scheduler.step();ema.step(core);step+=1
            if step%20==0 or step==1 or step==total:
                progress=dict(step=step,total_steps=total,epoch=epoch+1,total_epochs=cfg['epochs'],loss=float(loss.detach()),
                    lr=scheduler.get_last_lr()[0],best_development_max_coverage=best if best>=0 else None,best_epoch=best_epoch,
                    elapsed_seconds=time.time()-started,updated_unix=time.time(),physical_gpu=int(os.environ['CUDA_VISIBLE_DEVICES']),
                    model='D3_predicted_keypoint_diffusion',training_seed=42)
                save(folder/'progress.json',progress);print(progress,flush=True)
        average.eval();values=[]
        with torch.inference_mode():
            for batch in vbatches:
                batch={k:v.cuda(non_blocking=True) for k,v in batch.items()};value=average.compute_loss(batch)
                assert torch.isfinite(value);values.append((float(value),len(batch['action'])))
        save(folder/'offline_validation.json',dict(epoch=epoch+1,step=step,masked_noise_prediction_mse=sum(x*n for x,n in values)/sum(n for _,n in values),episodes=21))
        if (epoch+1)%50==0 or epoch+1==cfg['epochs']:
            path=folder/'evaluated.pt'
            atomic_torch(path,dict(ema_model=cpu_state(average),epoch=epoch+1,step=step,config=cfg,
                predictor_checkpoint=frozen['checkpoint'],predictor_sha256=frozen['checkpoint_sha256']))
            digest=sha(path);actor=PredictedKeypointPolicy(predictor,average)
            stats=evaluate(actor,read(ROOT/'artifacts/protocol.json')['development_seeds'],
                ROOT/'outputs/D3/development'/f'epoch_{epoch+1:04d}',record=False,checkpoint_sha=digest)
            if stats['max_coverage']>best:
                import shutil
                best=stats['max_coverage'];best_epoch=epoch+1;shutil.copy2(path,folder/'best.pt')
                save(folder/'best_validation.json',dict(**stats,epoch=epoch+1,step=step,checkpoint_sha256=digest,predictor_sha256=frozen['checkpoint_sha256']))
            save(folder/'validation.json',dict(**stats,epoch=epoch+1,step=step,best_max_coverage=best,best_epoch=best_epoch,checkpoint_sha256=digest))
            average.kwargs.pop('generator',None)
        if (epoch+1)%10==0 or epoch+1==cfg['epochs']:
            atomic_torch(folder/'latest.pt',dict(model=cpu_state(core),ema_model=cpu_state(average),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),epoch=epoch+1,step=step,best=best,best_epoch=best_epoch,**rng_state()))
    save(folder/'train_complete.json',dict(status='complete',steps=step,total_steps=total,epochs=cfg['epochs'],
        best_max_coverage=best,best_epoch=best_epoch,best_checkpoint_sha256=sha(folder/'best.pt'),
        predictor_sha256=frozen['checkpoint_sha256'],training_seed=42,final_test_used=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['predictor','features','diffusion'],required=True);a=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ['4','7']
    ensure_sources();initialize(42)
    assert read(ROOT/'artifacts/geometry_interface_audit.json')['status']=='PASS'
    spec=read(ROOT/'artifacts/geometry_protocol.json')['configuration']
    {'predictor':train_predictor,'features':prepare_features,'diffusion':train_diffusion}[a.phase](spec)


if __name__=='__main__':main()
