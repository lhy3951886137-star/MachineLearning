"""Isolated xArm7 experiment. No files or workers in PushT are modified."""
from pathlib import Path
import datetime,hashlib,json,os

ROOT=Path(__file__).resolve().parent
GPU_UUID='GPU-989993aa-ac9e-9cf6-376e-dc9680ad2bea'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');temp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def beijing():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def init_torch(seed=42):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='2'
    import random,numpy as np,torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==GPU_UUID.removeprefix('GPU-')


def verify():
    p=ROOT/'artifacts/source_manifest.json'
    if not p.exists():return
    m=read(p)
    for name,h in m['files'].items():assert sha(ROOT/name)==h,name
    for name,h in m['assets'].items():assert sha(ROOT/name)==h,name
    assert sha(ROOT/'artifacts/protocol.json')==m['protocol_sha256']
