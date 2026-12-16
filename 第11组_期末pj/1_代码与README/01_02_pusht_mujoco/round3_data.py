"""Clean geometry and causal histories; original and recovery splits stay fixed."""
import json
import numpy as np
from round2_common import ROOT,features as old_features

R3=ROOT/'round3'
NAMES=['ee_x','ee_y','T_x','T_y','cos_T','sin_T','goal_minus_T_x','goal_minus_T_y','cos_delta','sin_delta']

def geometry(raw):
    r=np.asarray(raw,dtype=np.float32)
    return np.concatenate([r[...,:4],r[...,5:6],r[...,4:5],r[...,6:8]-r[...,2:4],(r[...,9]*r[...,5]+r[...,8]*r[...,4])[...,None],(r[...,8]*r[...,5]-r[...,9]*r[...,4])[...,None]],-1).astype(np.float32)

def context_sequence(e,history=3,previous_action=True):
    raw=e['states'];prior=e.get('prior_states',np.empty((0,10),np.float32))[-(history-1):] if history>1 else np.empty((0,10),np.float32)
    all_raw=np.concatenate([prior,raw]);n=len(raw)
    idx=np.arange(n)[:,None]+len(prior)-np.arange(history)[None]
    result=geometry(all_raw)[np.maximum(idx,0)].reshape(n,history*10)
    if previous_action:
        first=e.get('prior_action',np.zeros(2,np.float32))
        prev=np.concatenate([first[None],e['actions'][:-1]])
        result=np.concatenate([result,prev],-1)
    return result.astype(np.float32)

class History:
    def __init__(self,count=3,previous_action=True):
        self.count=count;self.use_action=previous_action;self.reset()
    def reset(self):
        self.raw=[];self.action=np.zeros(2,np.float32)
    def observe(self,raw):
        self.raw.append(np.asarray(raw,np.float32).copy());self.raw=self.raw[-self.count:]
        ordered=list(reversed(self.raw))
        while len(ordered)<self.count:ordered.append(ordered[-1])
        f=geometry(np.stack(ordered)).reshape(-1)
        return np.r_[f,self.action].astype(np.float32) if self.use_action else f
    def executed(self,action):self.action=np.asarray(action,np.float32).copy()

def load_groups(recovery=False,trim=160):
    groups={'base_train':[],'base_validation':[],'recovery_train':[],'recovery_validation':[]}
    base=json.loads((ROOT/'round2/base/manifest.json').read_text())
    for row in base['episodes']:
        with np.load(ROOT/'round2/base'/row['file']) as d:e={k:d[k].copy() for k in ['states','velocities','actions']}
        e.update(seed=row['seed'],source='base/'+row['file'],prior_states=np.empty((0,10),np.float32),prior_action=np.zeros(2,np.float32))
        groups['base_'+row['partition']].append(e)
    if recovery:
        manifest=json.loads((ROOT/'round2/recovery/complete.json').read_text())
        for row in manifest['episodes']:
            with np.load(ROOT/'round2/recovery'/row['file']) as d:
                start=max(0,len(d['actions'])-trim)
                preceding=np.concatenate([d['prefix_states'],d['states'][:start]])[-2:]
                prev=d['actions'][start-1] if start else d['prefix_actions'][-1]
                e={k:d[k][start:].copy() for k in ['states','velocities','actions']}
                e.update(seed=row['seed'],source='recovery/'+row['file'],prior_states=preceding.copy(),prior_action=prev.copy(),source_start=start)
            groups['recovery_'+row['partition']].append(e)
    train={e['seed'] for k,v in groups.items() if k.endswith('_train') for e in v};val={e['seed'] for k,v in groups.items() if k.endswith('_validation') for e in v}
    assert not train & val
    return groups

def attach_context(groups,mode='history',history=3,previous_action=True):
    for pool in groups.values():
        for e in pool:
            e['context']=old_features(e['states'],e['velocities']) if mode=='r2' else context_sequence(e,history,previous_action)
            if mode=='clean_padded':e['context']=np.pad(e['context'],((0,0),(0,11)))

def statistics(groups,mode,history,previous_action,safe_floor=True):
    train=groups['base_train']+groups['recovery_train']
    action=np.concatenate([e['actions'] for e in train]);am=action.mean(0);astd=action.std(0).clip(.1)
    if mode=='r2':
        a=np.concatenate([e['context'] for e in train]);mean=a.mean(0);std=a.std(0).clip(.01);std[18]=max(std[18],.05)
    else:
        a=np.concatenate([geometry(e['states']) for e in train]);gm=a.mean(0)
        floor=np.array([.02,.02,.02,.02,.02,.05,.02,.02,.02,.05],np.float32) if safe_floor else np.full(10,.01,np.float32)
        gs=np.maximum(a.std(0),floor)
        mean=np.tile(gm,history);std=np.tile(gs,history)
        if previous_action:mean=np.r_[mean,am];std=np.r_[std,astd]
        if mode=='clean_padded':mean=np.r_[mean,np.zeros(11,np.float32)];std=np.r_[std,np.ones(11,np.float32)]
    return dict(mean=mean.tolist(),std=std.tolist(),action_mean=am.tolist(),action_std=astd.tolist())
