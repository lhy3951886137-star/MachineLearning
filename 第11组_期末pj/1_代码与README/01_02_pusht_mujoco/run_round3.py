"""Feature audit -> matched baselines -> single-variable controls -> state models."""
import hashlib,json,os,sys,time,traceback,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'.numba-cache'))
os.environ.setdefault('TORCH_HOME',str(ROOT/'.torch-cache'))
os.environ.setdefault('PYTHONUTF8','1')
from round2_common import save_json
from round3_data import R3
from round3_train import config,ablation_config,train
from round3_runtime import baseline,Policy,evaluate

def status(stage,**values):
    row=dict(round=3,stage=stage,pid=os.getpid(),local_time=time.strftime('%Y-%m-%d %H:%M:%S'),**values)
    save_json(R3/'pipeline_status.json',row);save_json(ROOT/'pipeline_status.json',row);print(json.dumps(row),flush=True)

def stop_check():
    if (ROOT/'STOP_REQUESTED').exists():raise InterruptedError('Stop requested')

def freeze_plan():
    sources=['round3_data.py','round3_audit.py','round3_models.py','round3_runtime.py','round3_train.py','run_round3.py','push_t_env.py','act_model.py','round2_common.py']
    controls=[ablation_config('ablation_r2_noise_on',noise=True),ablation_config('ablation_r2_noise_off'),ablation_config('ablation_clean_no_noise',mode='clean_padded')]
    plan=dict(round=3,state_experiment_only=True,success_coverage=.95,gate_success_rate=.85,base_mix_gate=.60,development_seeds=list(range(900000,900050)),act_confirmation_seeds=list(range(930000,930050)),diffusion_confirmation_seeds=list(range(940000,940050)),controls=controls,act_base=config('act_history_base'),diffusion_base=config('diffusion_base',algorithm='diffusion',history=2,previous_action=False,state_dim=20,use_vae=False,kl_weight=0.,n_action_steps=8,lr=1e-4),mix_recovery_probability=.2,recovery_suffix_cap=160,ema_decay=.995,original_data_episodes=100,available_recovery_episodes=75,source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sources})
    path=R3/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=plan:raise RuntimeError('Round-three protocol/source changed; use a new experiment directory')
    save_json(path,plan)
    for f in sources:
        dest=R3/'source_snapshot'/f;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/f,dest)
    return plan

def candidate(name,steps=None):
    run=R3/'runs'/name;ck=run/'best.pt';summary=json.loads((run/'complete.json').read_text())
    import torch
    saved=torch.load(ck,map_location='cpu',weights_only=False);step=saved['step'];cfg=saved['config']
    execution=steps or cfg['n_action_steps']
    if execution==cfg['n_action_steps']:
        result=json.loads((run/f'eval_{step:06d}'/'validation_complete.json').read_text())
    else:
        folder=run/f'execution_{execution}'
        if (folder/'summary.json').exists():result=json.loads((folder/'summary.json').read_text())
        else:result=evaluate(Policy(ck,execution),list(range(900000,900050)),folder)
    return dict(run=name,checkpoint=str(ck),sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),n_action_steps=execution,success_rate=result['success_rate'],mean_max_coverage=result['mean_max_coverage'],mean_distance_at_max_mm=result['mean_distance_at_max_mm'],mean_angle_at_max_deg=result['mean_angle_at_max_deg'])

def branch(algorithm,plan):
    is_diffusion=algorithm=='diffusion';cfg=dict(plan['diffusion_base'] if is_diffusion else plan['act_base'])
    status('training_'+cfg['name'],target_steps=cfg['steps']);train(cfg);stop_check()
    status('comparing_execution_'+algorithm)
    candidates=[candidate(cfg['name'])]
    if not is_diffusion:candidates.append(candidate(cfg['name'],8))
    chosen=max(candidates,key=lambda c:(c['success_rate'],c['mean_max_coverage']))
    if chosen['success_rate']>=plan['base_mix_gate']:
        mixed=dict(cfg,name='diffusion_recovery' if is_diffusion else 'act_history_recovery',recovery=True,init_from=chosen['checkpoint'],n_action_steps=chosen['n_action_steps'])
        status('training_'+mixed['name'],target_steps=mixed['steps'],recovery_probability=.2)
        train(mixed);stop_check();candidates.append(candidate(mixed['name']))
    else:
        save_json(R3/f'{algorithm}_base_gate.json',dict(passed=False,required=.60,observed=chosen['success_rate'],action='Do not add recovery to an unqualified base policy'))
    chosen=max(candidates,key=lambda c:(c['success_rate'],c['mean_max_coverage']))
    save_json(R3/f'{algorithm}_candidates.json',dict(candidates=candidates,chosen=chosen))
    if chosen['success_rate']<.85:return False,chosen,None
    # Confirmation seeds are separate for the fallback model, and are never
    # used for sampling, training, checkpoint selection or horizon selection.
    save_json(R3/f'frozen_{algorithm}.json',chosen)
    folder=R3/f'confirmation_{algorithm}'
    status('confirming_'+algorithm,target_scenes=50)
    if (folder/'summary.json').exists():confirmation=json.loads((folder/'summary.json').read_text())
    else:confirmation=evaluate(Policy(chosen['checkpoint'],chosen['n_action_steps']),plan[algorithm+'_confirmation_seeds'],folder)
    return confirmation['success_rate']>=.85,chosen,confirmation

def run():
    plan=freeze_plan();stop_check()
    from round3_audit import run as audit
    status('auditing_observations');audit();stop_check()
    status('paired_baseline_evaluation',scenes_per_model=50);baseline();stop_check()
    comparison=[]
    for cfg in plan['controls']:
        status('training_'+cfg['name'],target_steps=cfg['steps'],validation_scenes=cfg['eval_count'])
        result=train(cfg);stop_check();comparison.append(dict(name=cfg['name'],**result))
        save_json(R3/'ablation_comparison.json',comparison)
    # The noise on/off pair must see exactly the same training windows.
    first=json.loads((R3/'runs/ablation_r2_noise_on/first_batches.json').read_text())
    second=json.loads((R3/'runs/ablation_r2_noise_off/first_batches.json').read_text())
    if first!=second:raise RuntimeError('Paired ablation sample streams differ')
    passed,chosen,confirmation=branch('act',plan)
    if not passed:
        status('starting_diffusion_fallback',act_development_success=chosen['success_rate'])
        passed,chosen,confirmation=branch('diffusion',plan)
    save_json(R3/'state_gate.json',dict(passed=passed,required=.85,selected=chosen,confirmation=None if confirmation is None else {k:v for k,v in confirmation.items() if k!='episodes'},vision_started=False))
    if passed:status('ready_for_vision',algorithm=chosen['run'],development_success=chosen['success_rate'],confirmation_success=confirmation['success_rate'])
    else:status('state_gate_not_met',development_success=chosen['success_rate'],confirmation_success=confirmation['success_rate'] if confirmation else None)

if __name__=='__main__':
    try:run()
    except InterruptedError:status('stopped')
    except BaseException as e:status('failed',error=repr(e));traceback.print_exc();sys.exit(1)
