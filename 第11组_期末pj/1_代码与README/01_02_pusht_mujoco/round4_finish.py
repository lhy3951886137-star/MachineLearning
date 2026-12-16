"""Frozen 100k checkpoint: compare execution 8/4, then independent confirmation."""
import json,hashlib,os
import torch
from round2_common import save_json
from round4_data import R4
from round4_runtime import Policy,evaluate

def finish():
    run=R4/'runs/precision_diffusion_100k';path=run/'best.pt' if (run/'best.pt').exists() else (R4.parent.parent.parent/'2_模型权重/01_02_pusht_mujoco/round4/runs/precision_diffusion_100k/best.pt') if (run/'best.pt').exists() else (R4.parent.parent.parent/'2_模型权重/01_02_pusht_mujoco/round4/runs/precision_diffusion_100k/best.pt');ck=torch.load(path,map_location='cpu',weights_only=False);step=ck['step']
    result=json.loads((run/f'eval_{step:06d}/validation_complete.json').read_text())
    candidates=[dict(execution=8,result=result)]
    save_json(R4/'finish_status.json',dict(status='comparing_execution',pid=os.getpid(),checkpoint_step=step))
    folder=R4/'execution4'
    alternate=json.loads((folder/'summary.json').read_text()) if (folder/'summary.json').exists() else evaluate(Policy(path,4),list(range(9100000,9100050)),folder)
    candidates.append(dict(execution=4,result=alternate));chosen=max(candidates,key=lambda x:(x['result']['success_rate'],x['result']['mean_max_coverage']))
    frozen=dict(checkpoint=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),step=step,execution=chosen['execution'],development_success=chosen['result']['success_rate'])
    save_json(R4/'frozen_precision_model.json',frozen)
    confirm=None
    if frozen['development_success']>=.85:
        save_json(R4/'finish_status.json',dict(status='confirming',pid=os.getpid(),target_scenes=50))
        folder=R4/'confirmation'
        confirm=json.loads((folder/'summary.json').read_text()) if (folder/'summary.json').exists() else evaluate(Policy(path,chosen['execution']),list(range(9200000,9200050)),folder)
    passed=bool(confirm is not None and confirm['success_rate']>=.85)
    result=dict(passed=passed,required=.85,selected=frozen,candidates=[dict(execution=c['execution'],**{k:v for k,v in c['result'].items() if k!='episodes'}) for c in candidates],confirmation=None if confirm is None else {k:v for k,v in confirm.items() if k!='episodes'},vision_started=False)
    save_json(R4/'state_gate.json',result);save_json(R4/'finish_status.json',dict(status='complete',pid=os.getpid(),passed=passed));return result

if __name__=='__main__':finish()
