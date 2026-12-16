"""Isolated GPU2 experiment utilities; no access to the running BID experiment."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import subprocess

ROOT = Path(__file__).resolve().parent
GPU_UUID = "GPU-989993aa-ac9e-9cf6-376e-dc9680ad2bea"


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def save(name, value):
    p = ROOT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix(p.suffix + ".tmp")
    q.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    q.replace(p)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def gpu_snapshot():
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
    try:
        return subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_id}", "--query-gpu=index,uuid,pci.bus_id,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
    except Exception:
        return "nvidia-smi unavailable"


def init_torch(seed=42):
    import numpy as np
    import torch
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def prepare_sapien():
    """Initialize SAPIEN GPU/PhysX cleanly on any compatible Linux GPU host."""
    import ctypes
    if Path('/etc/vulkan/icd.d/nvidia_icd.json').exists():
        os.environ.setdefault('VK_ICD_FILENAMES', '/etc/vulkan/icd.d/nvidia_icd.json')
    import sapien
    import sapien.physx as physx
    device = sapien.Device('cuda:0')
    library = ROOT / 'vendor/physx/libPhysXGpu_64.so'
    receipt_path = ROOT / 'vendor/physx_library_receipt.json'
    lib_sha = None
    if not physx.is_gpu_enabled() and library.exists():
        try:
            ctypes.CDLL('libcuda.so', ctypes.RTLD_GLOBAL)
            ctypes.CDLL(str(library), ctypes.RTLD_LOCAL)
            physx._enable_gpu()
            if receipt_path.exists():
                lib_sha = read('vendor/physx_library_receipt.json').get('library_sha256')
        except OSError:
            pass
    if not physx.is_gpu_enabled():
        try:
            physx._enable_gpu()
        except Exception:
            pass
    return dict(sapien_cuda_id=getattr(device, 'cuda_id', 0), sapien_pci=str(getattr(device, 'pci_string', '')),
                sapien_name=str(getattr(device, 'name', '')), physx_version=physx.version(),
                physx_gpu_enabled=bool(physx.is_gpu_enabled()), physx_library_sha256=lib_sha)
