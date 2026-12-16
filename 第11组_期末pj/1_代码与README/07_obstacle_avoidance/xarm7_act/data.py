"""Whole-layout splits and future-action padding masks; no teacher truth in actor observations."""
import numpy as np
import torch
from common import ROOT,read,save,sha


class Episodes:
    def __init__(self,split):
        self.manifest=read(ROOT/'data'/split/'manifest.json');assert self.manifest['status']=='complete'
        self.episodes=[]
        for row in self.manifest['accepted']:
            p=ROOT/'data'/split/f"seed_{row['seed']}.npz";assert sha(p)==row['raw_sha256']
            with np.load(p) as z:episode={k:z[k].copy() for k in z.files}
            assert episode['states'].shape==(len(episode['actions']),17)
            assert episode['images'].shape[1:]==(2,128,128,3)
            assert np.array_equal(episode['states'][1:],episode['post_states'][:-1])
            assert row['last']['success'] and not row['any_collision']
            self.episodes.append(episode)

    def pack(self,samples):
        states=[];images=[];actions=[];padding=[]
        for episode_index,t in samples:
            e=self.episodes[episode_index];n=len(e['actions'])
            index=np.minimum(np.arange(t,t+50),n-1)
            states.append(e['states'][t]);images.append(e['images'][t].transpose(0,3,1,2));actions.append(e['actions'][index]);padding.append(np.arange(50)>=n-t)
        return (dict(state=torch.from_numpy(np.stack(states)).cuda(),images=torch.from_numpy(np.stack(images)).cuda()),
                torch.from_numpy(np.stack(actions)).cuda(),torch.from_numpy(np.stack(padding)).cuda())

    def sample(self,rng,batch):
        samples=[]
        for _ in range(batch):
            i=int(rng.integers(len(self.episodes)));samples.append((i,int(rng.integers(len(self.episodes[i]['actions'])))))
        return self.pack(samples)

    def validation_batches(self,batch=16):
        samples=[(i,int(t)) for i,e in enumerate(self.episodes) for t in np.linspace(0,len(e['actions'])-1,4,dtype=int)]
        for j in range(0,len(samples),batch):yield self.pack(samples[j:j+batch])


def statistics():
    path=ROOT/'artifacts/normalization.json'
    if path.exists():return read(path)['statistics']
    episodes=Episodes('base_train');states=np.concatenate([e['states'] for e in episodes.episodes]);actions=np.concatenate([e['actions'] for e in episodes.episodes])
    stats=dict(state_mean=states.mean(0).tolist(),state_std=np.maximum(states.std(0),.02).tolist(),
        action_mean=actions.mean(0).tolist(),action_std=np.maximum(actions.std(0),.05).tolist())
    save(path,dict(statistics=stats,fitted_split='base_train_only',base_training_parent_seeds=[r['seed'] for r in episodes.manifest['accepted']],
        source_manifest_sha256=sha(ROOT/'data/base_train/manifest.json'),reused_unchanged_for_finetuning_and_evaluation=True))
    return stats
