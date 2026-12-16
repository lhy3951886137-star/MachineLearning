"""Frozen round-two plan: geometry -> recovery -> confirmation -> gated RGB."""
import hashlib,json,os,sys,time,traceback,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'.numba-cache'))
os.environ.setdefault('TORCH_HOME',str(ROOT/'.torch-cache'))
os.environ.setdefault('PYTHONUTF8','1')
from round2_common import R2,Policy,evaluate,save_json

def status(stage,**values):
    row=dict(round=2,stage=stage,pid=os.getpid(),local_time=time.strftime('%Y-%m-%d %H:%M:%S'),**values)
    save_json(R2/'pipeline_status.json',row);save_json(ROOT/'pipeline_status.json',row)
    print(json.dumps(row),flush=True)

def stopped():
    if (ROOT/'STOP_REQUESTED').exists():raise InterruptedError('Stop requested')

def freeze_plan():
    sources=['act_model.py','push_t_env.py','collect.py','round2_common.py','round2_data.py','round2_diagnose.py','round2_train.py','round2_recovery.py','round2_vision_data.py','run_round2.py']
    plan=dict(round=2,original_best_checkpoint='runs/state_act/best.pt',feature_dim=21,velocity='causal backward difference at 20Hz',state_steps=20000,chunk_size=16,batch_size=32,dropout=.2,weight_decay=.001,use_vae=False,position_noise_m=.001,angle_noise_rad=.01,n_action_steps=1,temporal_ensemble=None,eval_every=2000,validation_seeds=list(range(900000,900050)),confirmation_seeds=list(range(920000,920050)),recovery_seeds=list(range(1000000,1000150)),recovery_target=75,recovery_minimum=50,recovery_terminal_coverage=.97,eval_success_coverage=.95,state_gate_success_rate=.85,vision_steps=50000,vision_batch_size=16,vision_eval_every=5000,vision_backbone_lr=1e-5,source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sources})
    path=R2/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=plan:raise RuntimeError('Round-two protocol/source changed; preserve this experiment and use a new round directory')
    save_json(path,plan)
    for f in sources:
        dest=R2/'source_snapshot'/f;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/f,dest)
    return plan

def run():
    plan=freeze_plan();stopped()
    from round2_data import export_base
    status('exporting_features');export_base()
    from round2_diagnose import diagnose
    status('diagnosing_baseline');diagnose()
    from round2_train import train
    stopped();status('training_state_geometry',target_steps=20000,validation_episodes=50)
    train();stopped()
    from round2_recovery import collect
    status('collecting_recovery',target_episodes=75,minimum_episodes=50,max_attempts=150)
    collect(R2/'runs/state_geometry/best.pt');stopped()
    status('training_state_recovery',target_steps=20000,validation_episodes=50)
    train(with_recovery=True);stopped()
    # Freeze the model before touching the fresh confirmation seeds. These
    # results are never used to select a checkpoint or to collect recovery data.
    checkpoint=R2/'runs/state_recovery/best.pt'
    frozen=dict(checkpoint=str(checkpoint),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    save_json(R2/'frozen_state_model.json',frozen)
    confirmation=R2/'confirmation/summary.json'
    if confirmation.exists():confirm=json.loads(confirmation.read_text())
    else:
        status('confirming_state',episodes=50)
        policy=Policy(checkpoint,1);confirm=evaluate(policy,plan['confirmation_seeds'],R2/'confirmation',traces=True)
    best=json.loads((R2/'runs/state_recovery/complete.json').read_text())
    passed=best['best_validation_success']>=.85 and confirm['success_rate']>=.85
    save_json(R2/'state_gate.json',dict(passed=passed,required=.85,development_success=best['best_validation_success'],confirmation_success=confirm['success_rate'],confirmation_ci95=confirm['success_ci95'],frozen_model=frozen))
    if not passed:
        status('state_gate_not_met',required=.85,development_success=best['best_validation_success'],confirmation_success=confirm['success_rate']);return
    stopped();status('rendering_recovery_rgb')
    from round2_vision_data import prepare
    prepare();stopped()
    status('training_vision',target_steps=50000)
    train(with_recovery=True,vision=True,steps=50000,eval_every=5000,run_name='vision_act');stopped()
    status('complete')

if __name__=='__main__':
    try:run()
    except InterruptedError:status('stopped')
    except BaseException as e:
        status('failed',error=repr(e));traceback.print_exc();sys.exit(1)
