"""Train/validation-only coordinate, timing, RGB and loss-mask audit."""
import numpy as np
import torch
from PIL import Image,ImageDraw
from dp_common import ROOT,BASE,Replay,Env,read,save,sha,initialize
from data import raw_arrays
from dp_data import Sequences
from geometry_model import KeypointCNN,PredictedKeypointPolicy,masked_mse,ensure_sources


def main():
    ensure_sources();initialize(42)
    spec=read(ROOT/'artifacts/geometry_protocol.json')['configuration'];gate=spec['interface_gate']
    replay=Replay();z,_=raw_arrays();train=replay.frames(replay.split['episodes']['train'])
    val=replay.frames(replay.split['episodes']['validation'])
    sealed=replay.frames(replay.split['episodes']['test'])
    assert not set(train)&set(val) and not set(train)&set(sealed) and not set(val)&set(sealed)
    labels={}
    for part,ids in [('train',train),('validation',val)]:
        labels[part+'_frame_ids']=ids
        labels[part+'_keypoints']=np.asarray(z['data/keypoint'].oindex[ids],np.float32)
        assert labels[part+'_keypoints'].shape==(len(ids),9,2)
        assert np.isfinite(labels[part+'_keypoints']).all()
        assert labels[part+'_keypoints'].min()>-85 and labels[part+'_keypoints'].max()<592
    out=ROOT/'geometry';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'labels.npz',**labels)
    state=np.asarray(replay.states[train],float);kp=labels['train_keypoints'].astype(float)
    delta=kp-state[:,None,2:4];c=np.cos(state[:,4,None]);s=np.sin(state[:,4,None])
    local=np.stack([c*delta[:,:,0]+s*delta[:,:,1],-s*delta[:,:,0]+c*delta[:,:,1]],-1)
    canonical=np.median(local,axis=0)
    ids=[]
    for ep in replay.split['episodes']['train']:
        a,b=int(replay.starts[ep]),int(replay.ends[ep])
        for t in range(a+2,b-2):
            diff=np.asarray(replay.states[t,2:]-replay.states[t-1,2:],float)
            if np.linalg.norm(diff[:2])+50*abs(diff[2])>.5:ids.append(t)
    ids=np.asarray(ids,np.int64);assert len(ids)>500
    lookup={int(t):k for t,k in zip(train,labels['train_keypoints'])}
    timing=[]
    for lag in [-1,0,1]:
        st=np.asarray(replay.states[ids+lag],float);c=np.cos(st[:,4,None]);s=np.sin(st[:,4,None])
        pred=np.stack([c*canonical[None,:,0]-s*canonical[None,:,1],s*canonical[None,:,0]+c*canonical[None,:,1]],-1)+st[:,None,2:4]
        error=np.linalg.norm(pred-np.stack([lookup[int(t)] for t in ids]),axis=-1)
        timing.append(dict(pose_index_offset=lag,rmse_world_px=float(np.sqrt(np.mean(error**2)))))
    zero=timing[1]['rmse_world_px'];assert zero<gate['zero_lag_keypoint_rmse_world_px_max'],timing
    assert min(timing[0]['rmse_world_px'],timing[2]['rmse_world_px'])>gate['off_lag_moving_error_ratio_min']*zero
    rng=np.random.default_rng(20261106);sample=ids[np.linspace(0,len(ids)-1,64).astype(int)]
    env=Env(legacy=True,render_action=False,render_size=96);env.seed(800000);env.reset()
    maes={-1:[],0:[],1:[]}
    for t in sample:
        st=np.asarray(replay.states[t],float)
        env.agent.position=tuple(st[:2]);env.block.angle=float(st[4]);env.block.position=tuple(st[2:4])
        env.space.reindex_shapes_for_body(env.agent);env.space.reindex_shapes_for_body(env.block)
        image=env.render('rgb_array').astype(float)
        for lag in maes:maes[lag].append(float(np.abs(image-np.asarray(replay.images[t+lag],float)).mean()))
    env.close();render={str(k):float(np.mean(v)) for k,v in maes.items()}
    assert render['0']<gate['render_same_frame_mae_max'],render
    assert render['0']<min(render['-1'],render['1']),render
    errors=[]
    checks=0
    for part in ['train','validation']:
        ds=Sequences(part)
        for i in rng.integers(0,len(ds),gate['sequence_alignment_checks']//2):
            f=ds.frame_indices(int(i));batch=ds[int(i)]
            assert np.array_equal(batch['action'].numpy(),np.asarray(replay.actions[f]))
            assert np.array_equal(batch['obs']['agent_pos'].numpy(),np.asarray(replay.states[f[:2],:2]))
            assert torch.equal(batch['obs']['image'],torch.from_numpy(np.asarray(replay.images[f[:2]]).transpose(0,3,1,2).copy()).float()/255)
            x=batch['action'];n=ds.normalizer()['action'];errors.append(float((n.unnormalize(n.normalize(x))-x).abs().max()))
            checks+=1
    assert max(errors)<gate['coordinate_roundtrip_world_px_max']
    p=torch.randn(3,16,2,requires_grad=True);target=torch.randn_like(p);valid=torch.ones(3,16,dtype=torch.bool)
    valid[:,0]=False;valid[:,-4:]=False
    loss=masked_mse(p,target,valid);loss.backward();assert torch.equal(p.grad[~valid],torch.zeros_like(p.grad[~valid]))
    altered=target.clone();altered[~valid]+=100000
    assert torch.equal(loss,masked_mse(p,altered,valid))
    predictor=KeypointCNN();im=torch.from_numpy(np.asarray(replay.images[train[:2]]).transpose(0,3,1,2).copy()).float()/255
    target=torch.from_numpy(labels['train_keypoints'][:2]);value=predictor.loss(im,target)
    assert torch.isfinite(value);value.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in predictor.parameters())
    wrapper=PredictedKeypointPolicy(predictor.eval(),torch.nn.Identity())
    obs=dict(image=im[None],agent_pos=torch.from_numpy(np.asarray(replay.states[train[:2],:2]).copy())[None])
    features=wrapper.features(obs);assert features.shape==(1,2,20) and torch.isfinite(features).all()
    assert torch.equal(features[:,:,-2:],obs['agent_pos'])
    rejected=False
    try:wrapper.features(dict(**obs,truth_pose=torch.zeros(1,2,3)))
    except AssertionError:rejected=True
    assert rejected
    canvas=Image.new('RGB',(4*288,4*310),'white');draw=ImageDraw.Draw(canvas)
    all_ids=np.r_[sample[:8],val[np.linspace(0,len(val)-1,8).astype(int)]]
    val_lookup={int(t):k for t,k in zip(val,labels['validation_keypoints'])}
    colors=['red','blue','orange','purple','cyan','magenta','black','gold','lime']
    for j,t in enumerate(all_ids):
        x=(j%4)*288;y=(j//4)*310
        canvas.paste(Image.fromarray(np.asarray(replay.images[t])).resize((288,288)),(x,y))
        points=lookup[int(t)] if int(t) in lookup else val_lookup[int(t)]
        for k,(px,py) in enumerate(points*288/512):
            draw.ellipse((x+px-3,y+py-3,x+px+3,y+py+3),outline=colors[k],width=2)
            draw.text((x+px+3,y+py),str(k),fill=colors[k])
        draw.text((x+5,y+290),f'{"train" if j<8 else "validation"} frame {t}',fill='black')
    canvas.save(out/'label_alignment.png')
    report=dict(status='PASS',train_frames=len(train),validation_frames=len(val),sealed_test_frames_read=0,
        keypoint_shape=[9,2],coordinate_system='512world pixels; image96 factor96/512; padding16',
        canonical_keypoints_train_only=canonical.tolist(),pose_vs_recorded_keypoints=timing,
        moving_train_frames=len(ids),render_rgb_mae_by_frame_offset=render,render_restore_order='angle before position',
        sequence_alignment_checks=checks,normalizer_roundtrip_max_world_px=max(errors),
        labels_sha256=sha(out/'labels.npz'),geometry_protocol_sha256=sha(ROOT/'artifacts/geometry_protocol.json'),
        frozen_source_manifest_sha256=sha(ROOT/'artifacts/geometry_source_manifest.json'),
        invalid_padding_loss_and_gradient_masked=True,truth_actor_input_rejected=True,
        random_model_forward_backward_finite=True,optimizer_steps_in_audit=0,final_test_used=False)
    save(ROOT/'artifacts/geometry_interface_audit.json',report);print(report,flush=True)


if __name__=='__main__':main()
