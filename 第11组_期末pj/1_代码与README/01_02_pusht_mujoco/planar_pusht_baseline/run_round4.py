"""Serial stage gates: public CNN evaluation FIRST, then exactly one RGB CNN run."""
import concurrent.futures
import csv
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
PY=ROOT/'.venv/bin/python'
STATE=ROOT/'artifacts/round4_status.json'


def read(p):return json.loads(Path(p).read_text())


def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix('.tmp');temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False));temp.replace(p)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


status=dict(status='running',stage='preparation',pid=os.getpid(),running={},completed_training=[],planned_training_models=1,
            physical_gpus=[4,7],final_test_used=False,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())


def update(stage=None):
    if stage:status['stage']=stage;print('STAGE',stage,flush=True)
    status['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save(STATE,status)


def run_tasks(tasks):
    pending=list(tasks);active={}
    while pending or active:
        for task in list(pending):
            gpu=task['gpu'];slot=str(gpu)
            if slot in active:continue
            label=task['label'];log=ROOT/'logs'/f'{label}.log';stream=log.open('w')
            child=subprocess.Popen([str(PY)]+task['args'],cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu) if gpu!='cpu' else '',
                'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4'},stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            active[slot]=(child,stream,task);pending.remove(task)
            status['running'][slot]=dict(task=label,pid=child.pid,log=str(log),script=task['args'][0]);update()
        for slot,(child,stream,task) in list(active.items()):
            rc=child.poll()
            if rc is None:continue
            stream.close();del active[slot];del status['running'][slot];update()
            if rc:
                for c,s,_ in active.values():c.terminate();s.close()
                raise RuntimeError(f"{task['label']} exited {rc}; log={ROOT/'logs'/(task['label']+'.log')}")
            print('Completed',task['label'],flush=True)
        if pending or active:time.sleep(3)


def comparison():
    result={m:read(ROOT/f'outputs/{m}/acceptance/summary.json') for m in ['A0','A1','D0']}
    spec=read(ROOT/'artifacts/protocol.json');seeds=spec['public_acceptance_seeds']
    for seed in seeds:
        initial=[read(ROOT/f'outputs/{m}/acceptance/seed_{seed}.json')['initial_state'] for m in result]
        assert initial[0]==initial[1]==initial[2],'Initial states differ'
    paired=[];rng=np.random.default_rng(20261104)
    tables={m:list(csv.DictReader((ROOT/f'outputs/{m}/acceptance/episodes.csv').open())) for m in result}
    metrics=['success','max_coverage','final_coverage','pusher_direction_reversals','action_total_variation_px',
             'coverage_cumulative_decline','block_angular_velocity_total_variation_rad_s']
    for ref in ['A0','A1']:
        for key in metrics:
            a={int(r['env_seed']):float(r[key]) for r in tables['D0']};b={int(r['env_seed']):float(r[key]) for r in tables[ref]}
            delta=np.asarray([a[s]-b[s] for s in seeds]);boot=delta[rng.integers(0,len(seeds),(2000,len(seeds)))].mean(1)
            paired.append(dict(model='D0',reference=ref,metric=key,difference=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist()))
    save(ROOT/'artifacts/stage0_comparison.json',dict(summaries=result,paired_differences=paired,n_initial_states=50,
         initial_states_identical=True,cohort='830000 acceptance / diagnostic, not final test',
         caveat='D0 is an external pretrained model with overlapping original demonstrations and its own normalizer; not a same-data causal algorithm comparison'))
    gate=spec['stage0']['gate'];d=result['D0'];accepted=d['n']==50 and d['success']>=gate['success_min'] and d['max_coverage']>=gate['mean_max_coverage_min']
    save(ROOT/'artifacts/stage0_decision.json',dict(accepted=accepted,observed=d,thresholds=gate,interface_audit='PASS',final_test_used=False))
    return accepted


def main():
    lock=(ROOT.parent/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if STATE.exists():
        old=read(STATE)
        for name in ['completed_training','started_utc']:status[name]=old.get(name,status[name])
    update('stage0_wait_official_pretrained_download')
    while True:
        b=read(ROOT/'artifacts/bootstrap_status.json') if (ROOT/'artifacts/bootstrap_status.json').exists() else {}
        if b.get('status')=='complete':break
        if b.get('status')=='failed':raise RuntimeError(f'Official setup failed: {b}')
        update();time.sleep(10)
    manifest={p.name:sha(p) for p in ROOT.glob('*.py')}
    save(ROOT/'artifacts/source_manifest.json',manifest)
    update('stage0_interface_and_temporal_audit')
    if not (ROOT/'artifacts/interface_audit.json').exists():run_tasks([dict(label='interface_audit',gpu='cpu',args=['audit_interface.py'])])
    assert read(ROOT/'artifacts/interface_audit.json')['status']=='PASS'
    update('stage0_public_inference_smoke')
    if not (ROOT/'outputs/D0/smoke/summary.json').exists():run_tasks([dict(label='D0_smoke',gpu=4,args=['evaluate_dp.py','--model','D0','--cohort','smoke'])])
    update('stage0_public_CNN_unified_environment_acceptance')
    tasks=[dict(label=f'{m}_acceptance',gpu=4 if m=='D0' else 7,args=['evaluate_dp.py','--model',m,'--cohort','acceptance'])
           for m in ['D0','A0','A1'] if not (ROOT/f'outputs/{m}/acceptance/summary.json').exists()]
    run_tasks(tasks)
    if not comparison():
        status.update(status='needs_attention',reason='Public standard CNN did not pass the registered unified-environment acceptance gate; no training started')
        update('stage0_acceptance_gate_failed');return
    update('stage1_one_standard_RGB_CNN_training')
    if not (ROOT/'runs/D1_rgb_cnn_s42/train_complete.json').exists():run_tasks([dict(label='D1_rgb_cnn_s42',gpu=4,args=['train_rgb_dp.py'])])
    status['completed_training']=['D1_rgb_cnn_s42']
    best=read(ROOT/'runs/D1_rgb_cnn_s42/best_validation.json');gate=read(ROOT/'artifacts/protocol.json')['stage1']['gate']
    accepted=best['success']>=gate['success_min'] and best['max_coverage']>=gate['mean_max_coverage_min']
    save(ROOT/'artifacts/stage1_decision.json',dict(accepted=accepted,observed=best,thresholds=gate,final_test_used=False))
    if accepted:
        status.update(status='awaiting_stage_continuation',reason='One standard CNN run has finished and passed; next implement one predicted-keypoint baseline and masked Near-Goal mixed-data comparison, sequentially',agent_continuation_required=True)
        update('stage2_geometry_and_fine_pushing_design_pending')
    else:
        status.update(status='needs_attention',reason='Standard CNN completed but did not pass development gate; later architectures/fine-tuning remain gated')
        update('stage1_development_gate_failed')


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        status.update(status='failed',error=repr(exc));update();raise
