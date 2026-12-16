"""Real-data CUDA optimization smoke test before the long run."""
import json,time
from pathlib import Path
import numpy as np
import torch
from act_model import ACT
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(4);torch.manual_seed(123)
paths=sorted((ROOT/'data').glob('episode_*.npz'))
with np.load(paths[0]) as d:
    raw=d['states'];actions=d['actions'];images=d['images']
states=(raw-raw.mean(0))/raw.std(0).clip(.02)
indices=np.random.default_rng(123).integers(0,len(raw)-16,32)
x=torch.tensor(states[indices],device='cuda')
y=torch.tensor(np.stack([actions[t:t+16] for t in indices]),device='cuda')
model=ACT().cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
losses=[];started=time.monotonic()
for i in range(150):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):loss=(model(x)-y).abs().mean()
    assert torch.isfinite(loss)
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
result=dict(first_10_loss=float(np.mean(losses[:10])),last_10_loss=float(np.mean(losses[-10:])),steps=150,seconds=time.monotonic()-started,state_peak_gb=torch.cuda.max_memory_allocated()/1e9)
assert result['last_10_loss']<result['first_10_loss']*.8,result
if (ROOT/'resnet18-f37072fd.pth').exists():
    del model,opt,x,y
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    model=ACT(vision=True).cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-5)
    x=torch.tensor(states[indices[:16]],device='cuda');y=torch.tensor(np.stack([actions[t:t+16] for t in indices[:16]]),device='cuda')
    im=torch.tensor(images[indices[:16]].transpose(0,3,1,2),device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):loss=(model(x,im)-y).abs().mean()
    loss.backward();opt.step()
    assert torch.isfinite(loss)
    result.update(vision_loss=float(loss.detach()),vision_batch=16,vision_peak_gb=torch.cuda.max_memory_allocated()/1e9)
(ROOT/'gpu_smoke.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
