"""Export small causal state caches without decompressing RGB videos/images."""
import hashlib,json
import numpy as np
from round2_common import ROOT,R2,episode_velocities,features,atomic_npz,save_json

def export_base():
    out=R2/'base';out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():return json.loads((out/'manifest.json').read_text())
    split=json.loads((ROOT/'runs/state_act/config.json').read_text())['split']
    rows=[]
    for i,path in enumerate(sorted((ROOT/'data').glob('episode_*.npz'))):
        with np.load(path) as d:raw=d['states'].copy();actions=d['actions'].copy();seed=int(d['seed'])
        vel=episode_velocities(raw)
        assert len(raw)==len(actions) and raw.shape[1]==10
        assert np.isfinite(features(raw,vel)).all() and abs(actions).max()<=1
        assert np.max(abs(np.linalg.norm(raw[:,4:6],axis=1)-1))<1e-5
        atomic_npz(out/path.name,states=raw,velocities=vel,actions=actions,seed=np.int64(seed))
        rows.append(dict(file=path.name,seed=seed,frames=len(raw),partition='train' if i in split['train'] else 'validation',source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    result=dict(episodes=rows,feature_version='relative_velocity_v1',feature_dim=21,velocity_source='causal backward differences of saved pre-action states at 20Hz; first frame zero',position_noise_m=.001,angle_noise_rad=.01,original_split=split)
    save_json(out/'manifest.json',result)
    return result

def datasets(with_recovery=False,with_images=False):
    manifest=export_base();groups={'base_train':[],'base_validation':[],'recovery_train':[],'recovery_validation':[]}
    for row in manifest['episodes']:
        with np.load(R2/'base'/row['file']) as d:e={k:d[k].copy() for k in ['states','velocities','actions']}
        e.update(seed=row['seed'],source='base/'+row['file'])
        if with_images:
            with np.load(ROOT/'data'/row['file']) as d:e['images']=d['images'].copy()
        groups['base_'+row['partition']].append(e)
    if with_recovery:
        cm=json.loads((R2/'recovery/complete.json').read_text())
        for row in cm['episodes']:
            with np.load(R2/'recovery'/row['file']) as d:e={k:d[k].copy() for k in ['states','velocities','actions']}
            e.update(seed=row['seed'],source='recovery/'+row['file'])
            if with_images:
                with np.load(R2/'recovery_rgb'/row['file']) as d:e['images']=d['images'].copy()
            groups['recovery_'+row['partition']].append(e)
        assert not ({e['seed'] for e in groups['recovery_train']} & {e['seed'] for e in groups['recovery_validation']})
    train=groups['base_train']+groups['recovery_train'];val=groups['base_validation']+groups['recovery_validation']
    assert not ({e['seed'] for e in train} & {e['seed'] for e in val})
    return groups

if __name__=='__main__':
    m=export_base();print(json.dumps(dict(episodes=len(m['episodes']),frames=sum(r['frames'] for r in m['episodes']),feature_dim=m['feature_dim'])))
