"""Smoke only940000 seeds, device parity and saved-frame checks before unsealing."""
import argparse
import gc
import os
import subprocess
import numpy as np
import torch
import cv2
from dp_common import ROOT, Env, read, save, sha
from final_common import ensure_final, initialize_final, load_final
from recovery_data import causal_observation
from evaluate_dp import evaluate
from export_final_videos import write_video


@torch.inference_mode()
def parity_probe(path):
    initialize_final();spec=ensure_final();images=[];pushers=[];states=[]
    for seed in spec['interface']['smoke_seeds']:
        env=Env(legacy=True,render_action=False,render_size=96);env.seed(seed);state=env.reset();frame=env.render('rgb_array')
        images.append([frame.copy(),frame.copy()]);pushers.append([state[:2].copy(),state[:2].copy()]);states.append(state);env.close()
    model,_,_,_=load_final('D1');model.reset()
    model.kwargs['generator']=torch.Generator(device='cuda').manual_seed(20261104)
    output=model.predict_action(causal_observation(images,pushers,'cuda'))
    assert torch.equal(output['action'],output['action_pred'][:,1:9])
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,actions=output['action'].float().cpu().numpy(),RGB=np.asarray(images),
        pusher=np.asarray(pushers),initial_states=np.asarray(states))
    del model;gc.collect();torch.cuda.empty_cache()


def main():
    initialize_final();spec=ensure_final(full=True)
    assert not (ROOT/'artifacts/final_test_unseal.json').exists()
    from finalize_round4 import wilson
    zero=wilson(0,50);one=wilson(50,50)
    assert zero[0]<1e-12 and .070<zero[1]<.072
    assert .928<one[0]<.930 and one[1]>1-1e-12
    sample=np.zeros(50);indices=np.random.default_rng(20261107).integers(0,50,(10000,50))
    assert np.array_equal(np.quantile(sample[indices].mean(1),[.025,.975]),[0.,0.])
    out=ROOT/'final/interface_audit';out.mkdir(parents=True,exist_ok=True)
    parity_probe(out/'gpu4.npz')
    with (out/'gpu7.log').open('w') as stream:
        p=subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'audit_final.py'),'--parity-probe',str(out/'gpu7.npz')],
            cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'7'},stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
    parity_error=None;inputs_same=False
    if p.returncode==0:
        with np.load(out/'gpu4.npz') as a,np.load(out/'gpu7.npz') as b:
            inputs_same=all(np.array_equal(a[k],b[k]) for k in ['RGB','pusher','initial_states'])
            parity_error=float(np.max(np.abs(a['actions']-b['actions'])))
    parallel=bool(inputs_same and parity_error is not None and parity_error<=spec['interface']['device_action_max_abs_error_px'])
    cases=[];initials={};initial_images={}
    for label in spec['unique_evaluations']:
        initialize_final();model,kind,stats,item=load_final(label)
        folder=out/label
        summary=evaluate(model,spec['interface']['smoke_seeds'],folder,kind=kind,stats=stats,
            checkpoint_sha=item['checkpoint_sha256'],record=True,batch_size=2,max_steps=16)
        assert summary['n']==2
        for seed in spec['interface']['smoke_seeds']:
            case=read(folder/f'seed_{seed}.json');trace=case['trace'];assert len(trace)>0
            if seed in initials:assert case['initial_state']==initials[seed]
            else:initials[seed]=case['initial_state']
            with np.load(folder/f'seed_{seed}.npz') as z:
                pre=z['images_pre'];post=z['post_frames96'];assert len(pre)==len(post)==len(trace)
                assert pre.dtype==post.dtype==np.uint8 and pre.shape[1:]==(96,96,3)
                assert np.array_equal(pre[1:],post[:-1]),'Saved pre/post RGB has a time offset'
                if seed in initial_images:assert np.array_equal(pre[0],initial_images[seed])
                else:initial_images[seed]=pre[0].copy()
            assert all(np.isfinite(r['command']).all() and np.all((np.asarray(r['command'])>=0)&(np.asarray(r['command'])<=512)) for r in trace)
            assert all(trace[t]['pre_state']==trace[t-1]['post_state'] for t in range(1,len(trace)))
        cases.append(dict(label=label,checkpoint_sha256=item['checkpoint_sha256'],episodes=2,finite_actions=True,same_initial_states_and_RGB=True))
        del model;gc.collect();torch.cuda.empty_cache()
    frame=cv2.resize(initial_images[spec['interface']['smoke_seeds'][0]],(384,384),interpolation=cv2.INTER_NEAREST)
    write_video(out/'encoding_probe.mp4',[frame,frame,frame])
    cap=cv2.VideoCapture(str(out/'encoding_probe.mp4'));decoded=0
    while True:
        ok,picture=cap.read()
        if not ok:break
        assert picture.shape==(384,384,3);decoded+=1
    cap.release();assert decoded==3
    result=dict(status='PASS',canonical_policy_smoke_cases=cases,smoke_seeds=spec['interface']['smoke_seeds'],
        optimizer_steps=0,final_test_accessed=False,raw_frame_alignment_verified=True,
        same_initial_RGB_and_state_verified=True,device_inputs_identical=inputs_same,device_action_max_abs_error_px=parity_error,
        parallel_evaluations_allowed=parallel,device7_probe_returncode=p.returncode,
        allocation='registered two-GPU queues' if parallel else 'registered single-GPU4 fallback',
        H264_encoder_decode_verified=True,Wilson_boundary_and_identity_interval_checks=True,visual_inputs='causal RGB and pusher; D3 CNN predictions only',
        privileged_reference='A1 true-state ACT only; no Oracle MPC deployed',protocol_sha256=sha(ROOT/'artifacts/final_protocol.json'))
    save(ROOT/'artifacts/final_interface_audit.json',result);print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--parity-probe');args=parser.parse_args()
    if args.parity_probe:parity_probe(__import__('pathlib').Path(args.parity_probe))
    else:main()
