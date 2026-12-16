"""Serial continuation, under the original campaign lock; never opens final test."""
import datetime
import fcntl
import os
import subprocess
import time
from dp_common import ROOT,read,save,sha
from geometry_model import ensure_sources


STATE=ROOT/'artifacts/round4_status.json'
status={}


def update(stage=None):
    if stage:status['stage']=stage
    status['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(STATE,status);print(status,flush=True)


def run(label,args,gpu=4):
    log=ROOT/'logs'/f'{label}.log';log.parent.mkdir(exist_ok=True)
    with log.open('a') as stream:
        child=subprocess.Popen([str(ROOT/'.venv/bin/python')]+args,cwd=ROOT,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'' if gpu=='cpu' else str(gpu),
                 'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4'},
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        status['running']={str(gpu):dict(task=label,pid=child.pid,log=str(log),script=args[0])};update()
        rc=child.wait()
    status['running']={};update()
    if rc:raise RuntimeError(f'{label} exited {rc}; see {log}')


def main():
    global status
    lock=(ROOT.parent/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ensure_sources();assert read(ROOT/'artifacts/stage1_decision.json')['accepted']
    status=read(STATE)
    assert status['status'] in ['awaiting_stage_continuation','running','failed','needs_attention']
    status.update(status='running',pid=os.getpid(),running={},planned_training_models=3,
        planned_training_tasks=['D1_rgb_cnn_s42','D3_keypoint_cnn_s42','D3_predicted_keypoint_dp_s42'],
        agent_continuation_required=False,final_test_used=False,
        reason='Single registered predicted-keypoint geometry pilot, estimator then Diffusion, serially')
    update('stage2_geometry_interface_audit')
    if not (ROOT/'artifacts/geometry_interface_audit.json').exists():run('geometry_interface_audit',['audit_geometry.py'],'cpu')
    assert read(ROOT/'artifacts/geometry_interface_audit.json')['status']=='PASS'
    cfg=read(ROOT/'artifacts/geometry_protocol.json')['configuration']
    label=cfg['predictor']['label'];complete=ROOT/'runs'/label/'train_complete.json'
    update('stage2_train_visual_keypoint_estimator')
    if not complete.exists():run(label,['train_geometry.py','--phase','predictor'])
    if label not in status['completed_training']:status['completed_training'].append(label)
    if not read(complete)['accepted']:
        status.update(status='needs_attention',reason='Keypoint validation error gate failed; predicted-keypoint Diffusion not trained')
        save(ROOT/'artifacts/geometry_decision.json',dict(status='needs_attention',predictor=read(complete),diffusion_trained=False,final_test_used=False))
        update('stage2_keypoint_localization_gate_failed');return
    update('stage2_freeze_predictor_and_audit_diffusion')
    if not (ROOT/'artifacts/D3_diffusion_interface_audit.json').exists():run('geometry_feature_cache',['train_geometry.py','--phase','features'])
    assert read(ROOT/'artifacts/D3_diffusion_interface_audit.json')['status']=='PASS'
    label=cfg['diffusion']['label'];complete=ROOT/'runs'/label/'train_complete.json'
    update('stage2_train_one_predicted_keypoint_diffusion')
    if not complete.exists():run(label,['train_geometry.py','--phase','diffusion'])
    if label not in status['completed_training']:status['completed_training'].append(label)
    best=read(ROOT/'runs'/label/'best_validation.json');gate=cfg['diffusion']['development_gate']
    accepted=best['success']>=gate['success_min'] and best['max_coverage']>=gate['mean_max_coverage_min']
    save(ROOT/'artifacts/geometry_decision.json',dict(status='complete',development_gate_passed=accepted,
        observed=best,thresholds=gate,predictor=read(ROOT/'geometry/frozen_predictor.json'),
        interpretation='Geometry efficacy is exploratory; a negative D3 result does not change the accepted D1 parent',final_test_used=False))
    save(ROOT/'geometry/frozen_D3.json',dict(checkpoint=str(ROOT/'runs'/label/'best.pt'),
        checkpoint_sha256=sha(ROOT/'runs'/label/'best.pt'),predictor_sha256=best['predictor_sha256'],
        development=best,final_test_used=False))
    status.update(status='awaiting_stage_continuation',agent_continuation_required=True,
        reason='Registered geometry pilot finished; next preregister continuous training-source expert recovery, then equal-budget D1C/D2',
        geometry_development_gate_passed=accepted)
    update('stage3_continuous_expert_recovery_design_pending')


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        if status:
            status.update(status='failed',error=repr(exc));update()
        raise
