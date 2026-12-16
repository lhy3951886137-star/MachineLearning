"""Fresh RNR-DP behavior cloning; checkpoint selection uses native validation only."""
import datetime
import json
from pathlib import Path
import random
import subprocess
import sys
import time

from rnr_core import ROOT,default_config,runtime,make_agent,cached_windows,sha,dump
import numpy as np
import torch
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel


def main():
    audit=json.loads((ROOT/'interface_and_training_audit.json').read_text());assert audit['status']=='PASS'
    if (ROOT/'training_protocol.json').exists():raise RuntimeError('Preserve existing formal training; refusing overwrite')
    config=default_config();runtime_info=runtime(training=True)
    states,actions,dataset_info=cached_windows(config)
    torch.manual_seed(config['seed']);np.random.seed(config['seed']);random.seed(config['seed'])
    agent=make_agent(config);ema=EMAModel(parameters=agent.parameters(),power=.75)
    ema_agent=make_agent(config)
    optimizer=torch.optim.AdamW(agent.parameters(),lr=config['lr'],betas=tuple(config['adam_betas']),weight_decay=1e-6)
    scheduler=get_scheduler('cosine',optimizer=optimizer,num_warmup_steps=500,num_training_steps=config['total_iters'])
    source_paths=[ROOT/name for name in ['rnr_core.py','train_rnrdp.py','evaluate_rnrdp.py','audit_rnrdp.py']]
    source_paths+=list((ROOT/'vendor/rnrdp/rnrdp').rglob('*.py'))
    protocol={'config':config,'dataset':dataset_info,'runtime':runtime_info,
        'source_sha256':{str(p):sha(p) for p in source_paths},'author_pretrained_weights_loaded':False,
        'preflight_updates_excluded_from_formal_training':100,'start_time_beijing':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        'budget_note':'One local training seed, maximum 100000 optimizer updates; native validation every 10000; after 50000 stop if 3 successive native validations do not improve.',
        'paper_differences':['released data has 714 trajectories, paper reports 1000',
            'actual released actions and current environment are 6D, paper table reports 7D',
            'current deployment/validation uses 200 controls; paper table reports 100',
            'one seed and limited training budget; AMP bfloat16 training instead of full FP32']}
    dump(ROOT/'training_protocol.json',protocol)
    (ROOT/'checkpoints').mkdir(exist_ok=True);(ROOT/'validation').mkdir(exist_ok=True)
    torch.save({'agent':{k:v.detach().cpu() for k,v in agent.state_dict().items()},'config':config,'iteration':0},ROOT/'checkpoints/initial_random.pt')
    begun=time.monotonic();order=torch.randperm(len(states),device='cuda');position=0
    best_key=(-1.,-1.);best_path=None;best_iteration=0;stale=0;validations=[];recent=[]

    def save_checkpoint(iteration,path,resume=False):
        ema.copy_to(ema_agent.parameters())
        value={'agent':{k:v.detach().cpu() for k,v in agent.state_dict().items()},
            'ema_agent':{k:v.detach().cpu() for k,v in ema_agent.state_dict().items()},'iteration':iteration,
            'config':config,'data_sha256':dataset_info['source_sha256'],'training_protocol_sha256':sha(ROOT/'training_protocol.json')}
        if resume:value.update(optimizer=optimizer.state_dict(),ema=ema.state_dict(),lr_scheduler=scheduler.state_dict(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),sampler_order=order.cpu(),sampler_position=position)
        temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)

    with (ROOT/'logs/training_metrics.jsonl').open('w',buffering=1) as metrics:
        for iteration in range(1,config['total_iters']+1):
            if position+1024>len(states):order=torch.randperm(len(states),device='cuda');position=0
            idx=order[position:position+1024];position+=1024
            agent.train()
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=agent.compute_loss(states[idx],actions[idx])
            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite training loss at {iteration}')
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();scheduler.step();ema.step(agent.parameters())
            recent.append(float(loss.detach()))
            if iteration==1 or iteration%100==0:
                elapsed=time.monotonic()-begun
                status={'status':'training','iteration':iteration,'maximum_iterations':100000,
                    'mean_recent_loss':float(np.mean(recent)),'lr':optimizer.param_groups[0]['lr'],
                    'elapsed_seconds':elapsed,'updates_per_second':iteration/elapsed,
                    'best_native_validation_success_rate':best_key[0],'best_iteration':best_iteration,
                    'max_memory_allocated_bytes':torch.cuda.max_memory_allocated()}
                metrics.write(json.dumps(status)+'\n');dump(ROOT/'status.json',status);recent=[]
                if iteration%1000==0:print(json.dumps(status),flush=True)
            if iteration%5000==0:save_checkpoint(iteration,ROOT/'checkpoints/resume_latest.pt',resume=True)
            if iteration%10000==0:
                path=ROOT/f'checkpoints/step_{iteration}.pt';save_checkpoint(iteration,path)
                output=ROOT/f'validation/step_{iteration}.json'
                dump(ROOT/'status.json',{'status':'native_validation','iteration':iteration,'checkpoint':str(path)})
                with (ROOT/f'logs/validation_{iteration}.log').open('w') as log:
                    subprocess.run([sys.executable,str(ROOT/'evaluate_rnrdp.py'),'--checkpoint',str(path),
                        '--native-validation','--output',str(output)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                result=json.loads(output.read_text());assert result['optimizer_updates']==0
                key=(result['success_rate'],result['mean_maximum_coverage']);validations.append(result)
                if key>best_key:
                    best_key=key;best_iteration=iteration;best_path=path;stale=0
                    (ROOT/'models/rnrdp_best.pt').write_bytes(path.read_bytes())
                else:stale+=1
                dump(ROOT/'validation_summary.json',{'best_iteration':best_iteration,'best_success_rate':best_key[0],
                    'stale_evaluations':stale,'rows':[{k:r[k] for k in ['iteration','success_rate','mean_maximum_coverage']} for r in validations]})
                print(json.dumps({'validation_iteration':iteration,'native_success_rate':key[0],
                                  'best_iteration':best_iteration,'stale_evaluations':stale}),flush=True)
                if iteration>=50000 and stale>=3:break
    assert best_path is not None
    for path,expected in protocol['source_sha256'].items():assert sha(path)==expected,path
    result={'status':'complete','iterations':iteration,'selection_iteration':best_iteration,
        'best_native_success_rate':best_key[0],'best_native_mean_maximum_coverage':best_key[1],
        'best_checkpoint':'models/rnrdp_best.pt','best_checkpoint_sha256':sha(ROOT/'models/rnrdp_best.pt'),
        'elapsed_seconds':time.monotonic()-begun,'optimizer_updates':iteration,
        'training_trajectories':714,'training_transitions':70639,'source_hashes_unchanged':True,
        'training_protocol_sha256':sha(ROOT/'training_protocol.json'),
        'stop_reason':'native_validation_plateau' if iteration<100000 else 'predeclared_maximum_budget',
        'validation_target_test_seeds_disjoint':True}
    dump(ROOT/'training_summary.json',result);dump(ROOT/'status.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
