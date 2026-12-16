"""Serial, quality-gated recovery continuation; never trains a policy here."""
import datetime
import fcntl
import os
import subprocess
from dp_common import ROOT, read, save
from recovery_data import ensure_recovery

STATE=ROOT/'artifacts/round4_status.json'
status={}


def update(stage=None):
    if stage:status['stage']=stage
    status['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(STATE,status);print(status,flush=True)


def run(label,script,gpu):
    log=ROOT/'logs'/f'{label}.log';log.parent.mkdir(exist_ok=True)
    with log.open('a') as stream:
        child=subprocess.Popen([str(ROOT/'.venv/bin/python'),script],cwd=ROOT,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu) if gpu!='cpu' else '',
                 'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4'},
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        status['running']={str(gpu):dict(task=label,pid=child.pid,log=str(log),script=script)};update()
        code=child.wait()
    status['running']={};update()
    if code:raise RuntimeError(f'{label} exited {code}; see {log}')


def main():
    global status
    lock=(ROOT.parent/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ensure_recovery();status=read(STATE)
    assert status['status']=='awaiting_stage_continuation'
    assert read(ROOT/'artifacts/geometry_decision.json')['status']=='complete'
    assert read(ROOT/'runs/D3_predicted_keypoint_dp_s42/train_complete.json')['steps']==930250
    status.update(status='running',pid=os.getpid(),running={},agent_continuation_required=False,
        reason='Registered continuous training-source Oracle recovery; no policy training before data quality gate',
        recovery_training_started=False,final_test_used=False)
    update('stage3_continuous_recovery_interface_audit')
    if not (ROOT/'artifacts/recovery_interface_audit.json').exists():
        run('recovery_interface_audit','audit_recovery_interface.py',4)
    assert read(ROOT/'artifacts/recovery_interface_audit.json')['status']=='PASS'
    update('stage3_collect_continuous_expert_recovery')
    if not (ROOT/'recovery/collection_complete.json').exists():
        run('continuous_expert_recovery','collect_continuous_recovery.py',4)
    update('stage3_audit_continuous_expert_data')
    if not (ROOT/'recovery/quality_report.json').exists():
        run('continuous_recovery_quality','audit_continuous_recovery.py','cpu')
    quality=read(ROOT/'recovery/quality_report.json')
    if quality['status']!='PASS':
        status.update(status='needs_attention',reason='Continuous recovery data failed frozen quality gates',
            failed_gates=quality['failed_gates'],agent_continuation_required=False)
        update('stage3_recovery_quality_gate_failed');return
    status.update(status='awaiting_stage_continuation',agent_continuation_required=True,
        reason='Continuous expert recovery quality PASS; next register equal-budget D1C/D2 from same frozen D1')
    update('stage4_equal_budget_D1C_D2_registration_pending')


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        if status:
            status.update(status='failed',error=repr(exc));update()
        raise
