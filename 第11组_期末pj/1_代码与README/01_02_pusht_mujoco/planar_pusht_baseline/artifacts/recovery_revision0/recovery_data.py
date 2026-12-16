"""Continuous expert sequences. Truth is metadata, never an actor input."""
import numpy as np
import torch
from dp_common import ROOT, read, sha


def action_indices(decision, length):
    raw = int(decision) - 1 + np.arange(16)
    return np.clip(raw, 0, length - 1), (raw >= 0) & (raw < length)


def causal_observation(images, pushers, device):
    images = np.asarray(images)
    pushers = np.asarray(pushers, np.float32)
    assert images.shape[1:] == (2, 96, 96, 3)
    assert pushers.shape == (len(images), 2, 2)
    return dict(image=torch.from_numpy(images.transpose(0, 1, 4, 2, 3).copy()).to(device).float()/255,
                agent_pos=torch.from_numpy(pushers.copy()).to(device))


class CausalD1:
    def __init__(self, model):
        self.model = model

    def predict(self, obs):
        assert set(obs) == {'image', 'agent_pos'}, 'Truth/extra actor inputs forbidden'
        answer = self.model.predict_action(obs)
        assert torch.equal(answer['action'], answer['action_pred'][:, 1:9])
        actions = answer['action'].float().cpu().numpy()
        assert actions.shape == (len(obs['image']), 8, 2) and np.isfinite(actions).all()
        return np.clip(actions, 0, 512)


def masked_noise_mse(prediction, target, valid):
    weight = valid.to(prediction.dtype)[..., None].expand_as(prediction)
    assert weight.sum() > 0
    return ((prediction-target).square()*weight).sum()/weight.sum()


def ensure_recovery():
    from geometry_model import ensure_sources
    ensure_sources()
    manifest = read(ROOT/'artifacts/recovery_source_manifest.json')
    assert sha(ROOT/'artifacts/recovery_protocol.json') == manifest['protocol_sha256']
    for name, digest in manifest['files'].items():
        assert sha(ROOT/name) == digest, name
    for name, digest in manifest['reference_files'].items():
        assert sha(ROOT.parent/name) == digest, name
    spec = read(ROOT/'artifacts/recovery_protocol.json')['configuration']
    assert sha(spec['D1_parent']['checkpoint']) == spec['D1_parent']['checkpoint_sha256']
    for name in ['D3_frozen','predictor_frozen']:
        assert sha(spec[name]['checkpoint']) == spec[name]['checkpoint_sha256']
    for entry in spec['original_ACT_frozen'].values():
        assert sha(entry['path']) == entry['sha256']
    return spec


class ExpertWindows(torch.utils.data.Dataset):
    """Only quality-approved training branches; one parent per sequence."""
    def __init__(self, require_quality=True):
        if require_quality:
            assert read(ROOT/'recovery/quality_report.json')['status'] == 'PASS'
        self.index = read(ROOT/'recovery/training_index.json')['windows']

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        item = self.index[index]
        with np.load(ROOT/item['path']) as z:
            t = item['decision']; ids, valid = action_indices(t, len(z['executed_action_xy']))
            # RGB_history[0] is the real previous frame from the D1 prefix.
            # No frame or action from another recovery branch can enter this item.
            images = z['RGB_history'][t:t+2]
            pushers = z['pusher_history'][t:t+2]
            return dict(obs=dict(image=torch.from_numpy(images.transpose(0,3,1,2).copy()).float()/255,
                                 agent_pos=torch.from_numpy(pushers.astype(np.float32).copy())),
                        action=torch.from_numpy(z['executed_action_xy'][ids].astype(np.float32).copy()),
                        action_valid=torch.from_numpy(valid))
