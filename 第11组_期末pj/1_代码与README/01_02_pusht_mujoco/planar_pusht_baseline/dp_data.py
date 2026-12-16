"""Official two-observation/horizon16 sequence convention, immutable split."""
import numpy as np
import torch
from dp_common import ROOT, BASE, Replay, read, save
from diffusion_policy.common.sampler import create_indices
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.common.normalize_util import get_image_range_normalizer


class Sequences(torch.utils.data.Dataset):
    def __init__(self, split='train'):
        self.replay=Replay()
        self.episode_ids=list(self.replay.split['episodes'][split])
        mask=np.zeros(len(self.replay.ends),bool);mask[self.episode_ids]=True
        self.indices=create_indices(self.replay.ends,16,mask,pad_before=1,pad_after=7)

    def frame_indices(self,index):
        b0,b1,s0,s1=self.indices[index]
        return np.clip(np.arange(16)+b0-s0,b0,b1-1)

    def __len__(self):return len(self.indices)

    def __getitem__(self,index):
        frames=self.frame_indices(index)
        return dict(obs=dict(image=torch.from_numpy(np.asarray(self.replay.images[frames[:2]]).transpose(0,3,1,2).copy()).float()/255,
                             agent_pos=torch.from_numpy(np.asarray(self.replay.states[frames[:2],:2],np.float32).copy())),
                    action=torch.from_numpy(np.asarray(self.replay.actions[frames],np.float32).copy()))

    def normalizer(self):
        idx=self.replay.frames(self.replay.split['episodes']['train'])
        normalizer=LinearNormalizer()
        normalizer.fit(dict(action=np.asarray(self.replay.actions[idx]),agent_pos=np.asarray(self.replay.states[idx,:2])),last_n_dims=1,mode='limits')
        normalizer['image']=get_image_range_normalizer()
        return normalizer
