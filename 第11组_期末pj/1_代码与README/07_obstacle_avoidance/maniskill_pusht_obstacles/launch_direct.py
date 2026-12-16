import os
import subprocess
import psutil
from common import ROOT,read
assert read('artifacts/user_evaluation_only_change.json')['status']=='training_stopped'
for p in psutil.process_iter(['pid','cmdline','status']):
    try:
        if p.info['status']==psutil.STATUS_ZOMBIE:continue
        if p.cwd()==str(ROOT) and any(x in ' '.join(p.info['cmdline'] or []) for x in ['train_ppo.py','train_act.py','run_pipeline.py','direct_evaluate.py']):
            raise RuntimeError(f'Conflicting existing worker {p.pid}')
    except (psutil.NoSuchProcess,psutil.AccessDenied):continue
assert not (ROOT/'artifacts/direct_eval_unseal.json').exists(),'Review existing direct outputs; never implicitly rerun'
env={**os.environ,'CUDA_VISIBLE_DEVICES':'2','CUDA_DEVICE_ORDER':'PCI_BUS_ID','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1',
    'PYTHONUNBUFFERED':'1','VK_ICD_FILENAMES':'/etc/vulkan/icd.d/nvidia_icd.json'}
with (ROOT/'logs/direct_evaluation.log').open('a') as f:
    p=subprocess.Popen([str(ROOT/'.venv/bin/python'),'direct_evaluate.py'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(dict(pid=p.pid,optimizer_updates=0,physical_gpu=2),flush=True)
