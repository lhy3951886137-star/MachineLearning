"""Frozen final workflow: audit, unseal once, bounded GPU4/7 evaluation, report."""
import datetime
import fcntl
import os
import subprocess
import time
from dp_common import ROOT, read, save, sha
from final_common import ensure_final

STATE=ROOT/'artifacts/round4_status.json';status={};children=[]


def update(stage=None):
    if stage:status['stage']=stage
    status['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save(STATE,status);print(status,flush=True)


def launch(label,args,gpu):
    log=ROOT/'logs'/f'{label}.log';stream=log.open('a')
    child=subprocess.Popen([str(ROOT/'.venv/bin/python')]+args,cwd=ROOT,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'' if gpu=='cpu' else str(gpu),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4'},
        stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT);stream.close()
    children.append(child)
    status['running'][str(gpu)]=dict(task=label,pid=child.pid,log=str(log),script=args[0]);update()
    return child


def wait_one(label,args,gpu):
    child=launch(label,args,gpu);code=child.wait();status['running']={};update()
    if code:raise RuntimeError(f'{label} exited{code}; see logs/{label}.log')


def main():
    global status
    lock=(ROOT.parent/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=ensure_final(full=True);status=read(STATE)
    assert status['status']=='awaiting_stage_continuation' and status['stage']=='stage5_candidate_or_final_freeze_pending'
    assert len(status['completed_training'])==5 and not status['final_test_used']
    status.update(status='running',pid=os.getpid(),running={},agent_continuation_required=False,
        reason='All models/controllers frozen; pre-registered paired final evaluation and same-run media export',
        final_test_used=False,final_evaluations_completed=[],final_evaluations_planned=spec['unique_evaluations'])
    update('stage6_final_interface_audit')
    if not (ROOT/'artifacts/final_interface_audit.json').exists():wait_one('final_interface_audit',['audit_final.py'],4)
    audit=read(ROOT/'artifacts/final_interface_audit.json');assert audit['status']=='PASS';ensure_final(full=True)
    queues={int(gpu):list(labels) for gpu,labels in spec['two_device_queues'].items()} if audit['parallel_evaluations_allowed'] else {4:list(spec['unique_evaluations'])}
    unseal=dict(unsealed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=sha(ROOT/'artifacts/final_protocol.json'),
        model_catalog_sha256=sha(ROOT/'artifacts/final_model_catalog.json'),interface_audit_sha256=sha(ROOT/'artifacts/final_interface_audit.json'),
        all_models_controllers_frozen_verified=True,all_training_complete=True,final_seed_cohort=spec['cohort'],GPU_queues=queues)
    assert not (ROOT/'artifacts/final_test_unseal.json').exists();save(ROOT/'artifacts/final_test_unseal.json',unseal)
    status['final_test_used']=True;update('stage6_final_paired_evaluation')
    live={}
    while any(queues.values()) or live:
        for gpu in queues:
            if gpu not in live and queues[gpu]:
                label=queues[gpu].pop(0);child=launch('final_'+label,['evaluate_final.py','--model',label],gpu)
                live[gpu]=(label,child)
        finished=[]
        for gpu,(label,child) in live.items():
            code=child.poll()
            if code is None:continue
            assert code==0,f'final_{label} exited{code}; see logs/final_{label}.log'
            complete=read(ROOT/'outputs/final'/label/'complete.json');assert complete['status']=='complete' and complete['n']==50
            status['final_evaluations_completed'].append(label);status['running'].pop(str(gpu),None);finished.append(gpu);update()
        for gpu in finished:live.pop(gpu)
        if live:time.sleep(2)
    ensure_final(full=True);update('stage6_statistics_and_same_run_videos')
    wait_one('final_statistics_and_videos',['finalize_round4.py'],'cpu')
    summary=read(ROOT/'artifacts/final_summary.json');assert summary['status']=='complete' and summary['unique_execution_episodes']==350
    status.update(status='complete',reason='Registered staged Diffusion round complete: frozen paired final tests, statistics, and original-run videos saved',
        agent_continuation_required=False,running={},final_summary=str(ROOT/'artifacts/final_summary.json'))
    update('complete')


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        for child in children:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:child.kill();child.wait()
        if status:status.update(status='failed',error=repr(exc));update()
        raise
