"""Parent-balanced causal windows; labels never cross an executed trajectory."""
import numpy as np
import torch
from common import ROOT, read, sha


class Windows:
    def __init__(self, entries):
        self.parents=[]
        for item in entries:
            assert sha(ROOT/item['arrays']) == item['sha256']
            with np.load(ROOT/item['arrays']) as z:
                state, post, action = z['state_pre'].copy(),z['state_post'].copy(),z['action'].copy()
            assert np.array_equal(state[1:],post[:-1]) and len(state)==len(action)>0
            assert state.shape[1]==43 and action.shape[1]==3
            self.parents.append((state,action))
        assert self.parents

    def batch(self, rng, count):
        observations, actions, padding=[],[],[]
        for parent in rng.integers(0,len(self.parents),count):
            states, labels=self.parents[parent]
            t=int(rng.integers(0,len(states)))
            valid=min(50,len(states)-t)
            target=np.zeros((50,3),np.float32);target[:valid]=labels[t:t+valid]
            mask=np.ones(50,bool);mask[:valid]=False
            observations.append(states[t]);actions.append(target);padding.append(mask)
        return tuple(torch.from_numpy(np.asarray(x)) for x in [observations,actions,padding])

    def validation(self):
        for states, labels in self.parents:
            for t in np.linspace(0,len(states)-1,4).astype(int):
                valid=min(50,len(states)-int(t));target=np.zeros((50,3),np.float32);target[:valid]=labels[t:t+valid]
                mask=np.ones(50,bool);mask[:valid]=False
                yield torch.from_numpy(states[t:t+1]),torch.from_numpy(target[None]),torch.from_numpy(mask[None])


def teacher_sets():
    manifest=read('artifacts/teacher_data_manifest.json')
    assert sha(ROOT/'data/teacher/statistics.json')==manifest['statistics_sha256']
    return Windows(manifest['training']),Windows(manifest['validation']),read('data/teacher/statistics.json')
