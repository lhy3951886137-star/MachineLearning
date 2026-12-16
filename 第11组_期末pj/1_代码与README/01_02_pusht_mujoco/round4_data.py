"""Explicit affine normalizers and separate legacy/precision datasets."""
import json
import numpy as np
from round2_common import ROOT
from round3_data import load_groups,context_sequence,geometry
R4=ROOT/'round4'

def groups(dataset):
    if dataset=='original':g=load_groups(False);g={'train':g['base_train'],'validation':g['base_validation']}
    else:
        manifest=json.loads((R4/'precision_data/complete.json').read_text());g={'train':[],'validation':[]}
        for row in manifest['episodes']:
            with np.load(R4/'precision_data'/row['file']) as d:e={k:d[k].copy() for k in ['states','actions','coverage']}
            e.update(seed=row['seed'],source=row['file']);g[row['partition']].append(e)
    for pool in g.values():
        for e in pool:
            e['context']=context_sequence(e,2,False)
            e['fine_indices']=np.flatnonzero(e.get('coverage',np.zeros(len(e['actions'])))>.70)
    assert not ({e['seed'] for e in g['train']} & {e['seed'] for e in g['validation']})
    return g

def from_legacy(stats):
    return dict(mode='MEAN_STD',state_center=stats['mean'],state_scale=stats['std'],action_center=stats['action_mean'],action_scale=stats['action_std'],source='preserved legacy checkpoint statistics')

def minmax(g):
    raw=np.concatenate([geometry(e['states']) for e in g['train']]);lo=raw.min(0);hi=raw.max(0)
    # Angles have known physical bounds; fitting a tiny cos(theta) range close
    # to 1 would magnify numerical perturbations for this narrow curriculum.
    lo[[4,5,8,9]]=-1.;hi[[4,5,8,9]]=1.
    center=(hi+lo)/2;scale=np.maximum((hi-lo)/2,.01)
    return dict(mode='MIN_MAX',state_center=np.tile(center,2).tolist(),state_scale=np.tile(scale,2).tolist(),state_low=np.tile(lo,2).tolist(),state_high=np.tile(hi,2).tolist(),action_center=[0.,0.],action_scale=[1.,1.],action_low=[-1.,-1.],action_high=[1.,1.],source='training partition extrema with 10mm minimum half-range; sin/cos and action use physical [-1,1] bounds; no observation clipping',state_training_quantiles=np.quantile(raw,[.0,.01,.5,.99,1.],axis=0).tolist())

class Sampler:
    def __init__(self,g,stats,seed,fine_probability=0.,batch=64,validation=False):
        self.pool=g['validation' if validation else 'train'];self.rng=np.random.default_rng(seed+(999 if validation else 0));self.stats=stats;self.fine=0. if validation else fine_probability;self.batch=batch;self.validation=validation
    def sample(self):
        ss=[];aa=[];mm=[]
        for _ in range(self.batch):
            e=self.pool[int(self.rng.integers(len(self.pool)))];choose_fine=not self.validation and self.rng.random()<self.fine
            if choose_fine and len(e['fine_indices']):t=int(self.rng.choice(e['fine_indices']))
            else:t=int(self.rng.integers(len(e['actions'])))
            n=min(16,len(e['actions'])-t);a=np.zeros((16,2),np.float32);a[:n]=e['actions'][t:t+n]
            ss.append(e['context'][t]);aa.append(a);mm.append(np.arange(16)<n)
        sc=np.asarray(self.stats['state_center'],np.float32);scale=np.asarray(self.stats['state_scale'],np.float32);ac=np.asarray(self.stats['action_center'],np.float32);ascale=np.asarray(self.stats['action_scale'],np.float32)
        return (np.asarray(ss)-sc)/scale,(np.asarray(aa)-ac)/ascale,np.asarray(mm)
