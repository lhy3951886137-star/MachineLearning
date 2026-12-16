"""Matched, parent-balanced original/recovery sampling for D1C and D2."""
import copy
import numpy as np
import torch
from dp_common import ROOT, read
from dp_data import Sequences
from recovery_data import action_indices


class OriginalMasked(Sequences):
    def __init__(self, partition='train'):
        super().__init__(partition)
        frames=np.asarray([self.frame_indices(i)[1] for i in range(len(self))])
        self.parents=np.searchsorted(self.replay.ends,frames,side='right')
        assert set(map(int,self.parents))==set(self.episode_ids)
        self.groups={int(p):np.flatnonzero(self.parents==p) for p in sorted(set(self.parents))}

    def __getitem__(self,index):
        value=super().__getitem__(index);_,_,start,end=self.indices[index]
        value['action_valid']=torch.from_numpy((np.arange(16)>=start)&(np.arange(16)<end))
        return value


class RecoveryMasked(torch.utils.data.Dataset):
    def __init__(self):
        assert read(ROOT/'recovery/quality_report.json')['status']=='PASS'
        self.index=read(ROOT/'recovery/training_index.json')['windows']
        allowed=set(read(ROOT/'artifacts/recovery_protocol.json')['configuration']['train_parent_seeds'])
        self.parents=np.asarray([w['parent_seed'] for w in self.index])
        assert set(map(int,self.parents))<=allowed
        self.groups={int(p):np.flatnonzero(self.parents==p) for p in sorted(set(self.parents))}
        # Decode each small branch once; never re-decompress RGB on every update.
        self.arrays={}
        for name in sorted({w['path'] for w in self.index}):
            with np.load(ROOT/name) as z:
                self.arrays[name]={k:z[k].copy() for k in ['RGB_history','pusher_history','executed_action_xy']}

    def __len__(self):return len(self.index)

    def __getitem__(self,index):
        item=self.index[index];z=self.arrays[item['path']];t=item['decision']
        ids,valid=action_indices(t,len(z['executed_action_xy']))
        return dict(obs=dict(image=torch.from_numpy(z['RGB_history'][t:t+2].transpose(0,3,1,2).copy()).float()/255,
                             agent_pos=torch.from_numpy(z['pusher_history'][t:t+2].astype(np.float32).copy())),
                    action=torch.from_numpy(z['executed_action_xy'][ids].astype(np.float32).copy()),
                    action_valid=torch.from_numpy(valid))


def collate(values):
    return dict(obs={k:torch.stack([v['obs'][k] for v in values]) for k in ['image','agent_pos']},
                action=torch.stack([v['action'] for v in values]),
                action_valid=torch.stack([v['action_valid'] for v in values]))


class PairedBatches:
    """First32 original draws match exactly; second32 differ only by data source."""
    def __init__(self,original,recovery,arm):
        assert arm in ['D1C','D2']
        self.original=original;self.recovery=recovery;self.arm=arm
        self.common=np.random.default_rng(2026110742)
        self.original_extra=np.random.default_rng(2026110743)
        self.recovery_extra=np.random.default_rng(2026110744)

    @staticmethod
    def draw(dataset,rng,count):
        parents=sorted(dataset.groups);indices=[]
        for _ in range(count):
            parent=parents[int(rng.integers(len(parents)))];group=dataset.groups[parent]
            indices.append(int(group[int(rng.integers(len(group)))]))
        return indices

    def next(self):
        common=self.draw(self.original,self.common,32)
        other=self.draw(self.original,self.original_extra,32) if self.arm=='D1C' else self.draw(self.recovery,self.recovery_extra,32)
        second=self.original if self.arm=='D1C' else self.recovery
        values=[self.original[i] for i in common]+[second[i] for i in other]
        return collate(values),dict(common_original_indices=common,second_indices=other,
            original_count=64 if self.arm=='D1C' else 32,recovery_count=0 if self.arm=='D1C' else 32)

    def state(self):
        return {n:copy.deepcopy(getattr(self,n).bit_generator.state) for n in ['common','original_extra','recovery_extra']}

    def restore(self,state):
        for n,value in state.items():getattr(self,n).bit_generator.state=value
