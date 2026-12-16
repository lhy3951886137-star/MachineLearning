"""Continuous actual expert commands and causal before-action RGB, grouped by layout."""
import argparse,time
import numpy as np
from common import ROOT,read,save,sha,verify,beijing
from environment import ArmEnv
from expert import plan


def collect(split):
    verify();spec=read(ROOT/'artifacts/protocol.json')['demonstrations'][split]
    folder=ROOT/'data'/split;folder.mkdir(parents=True,exist_ok=True)
    manifest_path=folder/'manifest.json'
    if manifest_path.exists() and read(manifest_path)['status']=='complete':return
    accepted=[];attempts=[];env=ArmEnv();started=time.time()
    try:
        for offset in range(spec['attempt_budget']):
            seed=spec['seed_start']+offset;meta_path=folder/f'seed_{seed}.json';raw_path=folder/f'seed_{seed}.npz'
            if meta_path.exists():
                meta=read(meta_path);attempts.append(meta)
                if meta['accepted']:assert raw_path.exists() and sha(raw_path)==meta['raw_sha256'];accepted.append(meta)
            else:
                states=[];images=[];actions=[];post=[];infos=[];meta=dict(seed=seed,split=split,accepted=False)
                try:
                    obs=env.reset(seed,spec['obstacles']);commands,planner=plan(env,seed)
                    meta.update(layout=env.layout,planner=planner)
                    collision=False
                    for command in (commands+[commands[-1]]*35)[:240]:
                        states.append(obs['state']);images.append(obs['images'])
                        obs,info=env.step(command);actions.append(info['actual_command']);post.append(obs['state']);infos.append(info)
                        collision|=info['obstacle_collision'] or info['self_collision']
                        if collision or info['success']:break
                    ok=bool(infos and infos[-1]['success'] and not collision)
                    meta.update(accepted=ok,steps=len(actions),any_collision=bool(collision),last=infos[-1],reason='qualified' if ok else 'actual_execution_quality_failed')
                    if ok:
                        states=np.stack(states);post=np.stack(post)
                        assert np.array_equal(states[1:],post[:-1])
                        temp=raw_path.with_suffix('.tmp.npz')
                        np.savez_compressed(temp,states=states,images=np.stack(images),actions=np.asarray(actions,np.float32),post_states=post)
                        temp.replace(raw_path);meta['raw_sha256']=sha(raw_path)
                        meta['labels']='actual continuous executed7-joint actuator targets; no stitched counterfactual or isolated correction labels'
                except (RuntimeError,AssertionError) as exc:
                    # All rejected teacher attempts remain visible. Unknown dependency/CUDA errors are fatal.
                    if isinstance(exc,RuntimeError) and not any(s in str(exc) for s in ['RRT-Connect budget','No geometrically valid']):raise
                    meta.update(reason='teacher_or_layout_rejected',error=repr(exc),steps=len(actions))
                save(meta_path,meta);attempts.append(meta)
                if meta['accepted']:accepted.append(meta)
            progress=dict(split=split,accepted=len(accepted),target=spec['count'],attempted=len(attempts),attempt_budget=spec['attempt_budget'],
                actual_accepted_actions=sum(x['steps'] for x in accepted),elapsed_seconds=time.time()-started,updated_beijing=beijing(),physical_gpu=2)
            save(ROOT/'artifacts/collection_progress.json',progress);print(progress,flush=True)
            if len(accepted)==spec['count']:break
        assert len(accepted)==spec['count'],('Insufficient qualified demonstrations',split,len(accepted),spec['count'])
        save(manifest_path,dict(status='complete',split=split,accepted=accepted,attempts=attempts,
            count=len(accepted),total_steps=sum(x['steps'] for x in accepted),normalizers_fitted=False,continuous_actual_execution=True))
    finally:env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',required=True);collect(p.parse_args().split)
