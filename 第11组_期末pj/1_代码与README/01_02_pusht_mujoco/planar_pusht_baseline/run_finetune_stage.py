"""Run matched D1C then D2 under the campaign lock; no final-test access."""
import datetime
import fcntl
import os
import subprocess
import numpy as np
from dp_common import ROOT, read, save, sha
from finetune_model import ensure_finetune

STATE=ROOT/'artifacts/round4_status.json'
status={}


def update(stage=None):
    if stage:status['stage']=stage
    status['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save(STATE,status);print(status,flush=True)


def run(label,args):
    log=ROOT/'logs'/f'{label}.log'
    with log.open('a') as stream:
        child=subprocess.Popen([str(ROOT/'.venv/bin/python')]+args,cwd=ROOT,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'4','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4'},
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        status['running']={'4':dict(task=label,pid=child.pid,log=str(log),script=args[0])};update()
        code=child.wait()
    status['running']={};update()
    if code:raise RuntimeError(f'{label} exited {code}; see {log}')


def development_record(arm,best,seed):
    folder=ROOT/'outputs/D1/development/epoch_0500' if best['step']==0 else ROOT/'outputs'/arm/'development'/f"step_{best['step']:05d}"
    return read(folder/f'seed_{seed}.json')


def comparison(c,d):
    seeds=read(ROOT/'artifacts/protocol.json')['development_seeds'];pairs=[]
    for seed in seeds:
        x=development_record('D1C',c,seed);y=development_record('D2',d,seed)
        assert x['initial_state']==y['initial_state']
        pairs.append((x['summary'],y['summary']))
    rng=np.random.default_rng(20261107);rows=[]
    for key in ['success','max_coverage','final_coverage','pusher_direction_reversals','action_total_variation_px',
                'coverage_cumulative_decline','block_angular_velocity_total_variation_rad_s']:
        delta=np.asarray([y[key]-x[key] for x,y in pairs]);boot=delta[rng.integers(0,len(seeds),(2000,len(seeds)))].mean(1)
        rows.append(dict(metric=key,D2_minus_D1C=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist()))
    return dict(cohort='840000 development; checkpoints selected on this cohort',n=20,initial_states_identical=True,
        differences=rows,single_seed_exploratory=True,final_test_used=False)


def main():
    global status
    lock=(ROOT.parent/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=ensure_finetune();status=read(STATE)
    assert status['status']=='awaiting_stage_continuation' and status['stage']=='stage4_equal_budget_D1C_D2_registration_pending'
    tasks=['D1_rgb_cnn_s42','D3_keypoint_cnn_s42','D3_predicted_keypoint_dp_s42']+[spec['labels'][a] for a in spec['serial_order']]
    status.update(status='running',pid=os.getpid(),running={},planned_training_models=5,planned_training_tasks=tasks,
        agent_continuation_required=False,recovery_training_started=False,
        reason='Same frozen D1 start, matched10000-update parent-balanced D1C then1:1 recovery D2',final_test_used=False)
    update('stage4_matched_finetune_interface_audit')
    if not (ROOT/'artifacts/finetune_interface_audit.json').exists():run('finetune_interface_audit',['audit_finetune.py'])
    assert read(ROOT/'artifacts/finetune_interface_audit.json')['status']=='PASS'
    for arm in spec['serial_order']:
        label=spec['labels'][arm];complete=ROOT/'runs'/label/'train_complete.json'
        status['recovery_training_started']=arm=='D2';update(f'stage4_train_{arm}')
        if not complete.exists():run(label,['train_finetune.py','--arm',arm])
        finished=read(complete);assert finished['steps']==spec['training']['updates']
        assert finished['source_parent_sha256']==spec['parent']['checkpoint_sha256']
        assert finished['normalizer_sha256']==spec['normalizer_sha256']
        assert sha(ROOT/'runs'/label/'best.pt')==finished['best_checkpoint_sha256']
        if label not in status['completed_training']:status['completed_training'].append(label)
        save(ROOT/'finetune'/f'frozen_{arm}.json',dict(checkpoint=str(ROOT/'runs'/label/'best.pt'),
            checkpoint_sha256=finished['best_checkpoint_sha256'],source_parent=spec['parent'],
            best=read(ROOT/'runs'/label/'best_validation.json'),complete=finished,final_test_used=False));update()
    c=read(ROOT/'runs'/spec['labels']['D1C']/'best_validation.json');d=read(ROOT/'runs'/spec['labels']['D2']/'best_validation.json')
    sampling_c=read(ROOT/'runs'/spec['labels']['D1C']/'sampling_audit.json');sampling_d=read(ROOT/'runs'/spec['labels']['D2']/'sampling_audit.json')
    assert sampling_c['common_first100_sha256']==sampling_d['common_first100_sha256']
    gate=spec['exploratory_data_gain_gate'];success=d['success']-c['success'];cov=d['max_coverage']-c['max_coverage']
    accepted=success>=-1e-12 and cov>=-gate['mean_max_coverage_decline_max'] and (success>=gate['success_gain_min']-1e-12 or cov>=gate['mean_max_coverage_gain_min']-1e-12)
    paired=comparison(c,d);save(ROOT/'artifacts/finetune_development_comparison.json',paired)
    save(ROOT/'artifacts/finetune_decision.json',dict(status='complete',D1C=c,D2=d,
        exploratory_data_gain_gate_passed=accepted,thresholds=gate,paired_development=paired,
        common_first100_original_draws_identical=True,final_test_used=False))
    status.update(status='awaiting_stage_continuation',agent_continuation_required=True,
        reason='Matched D1C/D2 finished and frozen; decide conditional candidates or preregister final paired comparison',
        exploratory_recovery_data_gain_passed=accepted)
    update('stage5_candidate_or_final_freeze_pending')


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        if status:status.update(status='failed',error=repr(exc));update()
        raise
