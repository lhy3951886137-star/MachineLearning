"""Official-policy construction and the existing, unchanged PushT simulator."""
import os
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import sys
import json
import hashlib
import random
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
UPSTREAM = ROOT / 'upstream/diffusion_policy'
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'round2_20261102'))
sys.path.insert(0, str(UPSTREAM))
import diffusion_policy
from model import ACT
from data import Replay, encode_state
from controlled_eval import Env, coverage
from omegaconf import OmegaConf
import hydra


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def initialize(seed=42):
    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def construct_policy(config=None):
    cfg = OmegaConf.load(ROOT/'public/official_config.yaml') if config is None else OmegaConf.create(config)
    return hydra.utils.instantiate(cfg.policy), cfg


def load_public(device='cuda'):
    import dill
    payload = torch.load(ROOT/'public/D0_official_rgb_cnn.ckpt', map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    model, _ = construct_policy(cfg)
    model.load_state_dict(payload['state_dicts']['ema_model'], strict=True)
    model = model.to(device).float().eval()
    return model, cfg


def load_dp(checkpoint, device='cuda'):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model, cfg = construct_policy(payload['config'])
    model.load_state_dict(payload['ema_model'], strict=True)
    return model.to(device).float().eval(), cfg


def oscillation(initial, trace):
    # Import a pinned diagnostic file without shadowing round3/common.py.
    import importlib.util
    spec=importlib.util.spec_from_file_location('round3_metrics', BASE/'round3_20261103/metrics.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.measure(initial, trace)


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))
