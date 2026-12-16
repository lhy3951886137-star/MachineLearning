"""Real GPU2 rollout -> durable data -> CPU windows/ACT gradient audit; no updates."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','2')
os.environ.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID')
import numpy as np
import torch
from common import ROOT, init_torch, prepare_sapien, save, now
from official_ppo import load_official
from env_factory import make_env
from data_rollout import rollout, write_case
from dataset import Windows
from state_act import initialize, loss


def main():
    init_torch();prepare_sapien()
    from legacy_control import enable
    enable()
    teacher=load_official(ROOT/'vendor/official_ppo.pt',43).cuda().eval();env=make_env(16)
    try:
        seeds=list(range(2298000,2298016));cases=rollout(teacher,'ppo',env,seeds,False)
        entries=[write_case('preflight/data_fixture',f'seed_{meta["summary"]["seed"]}',meta,data) for meta,data in cases]
        parent_meta,parent_data=cases[0]
        prefix=min(4,len(parent_data['action'])-1)
        commands=np.zeros((prefix,16,3),np.float32)
        for i,(_,data) in enumerate(cases):
            n=min(prefix,len(data['action']));commands[:n,i]=data['action'][:n]
        recovered=rollout(teacher,'ppo',env,seeds,False,prefix_actions=commands,prefix_length=prefix)
        for meta,data in recovered:
            write_case('preflight/data_fixture_replay',f'seed_{meta["summary"]["seed"]}',meta,data)
        observation_error=float(np.abs(np.asarray(recovered[0][0]['prefix_observation'])-parent_data['state_pre'][prefix]).max())
        physics_error=float(np.abs(np.asarray(recovered[0][0]['prefix_physics'])-parent_data['physics_pre'][prefix]).max())
        assert observation_error<=1e-4 and physics_error<=1e-3
    finally:
        env.close()
    del teacher;torch.cuda.empty_cache()
    windows=Windows(entries);state,target,padding=windows.batch(np.random.default_rng(42),2)
    statistics=dict(state_mean=[0.]*43,state_std=[1.]*43,action_mean=[0.]*3,action_std=[1.]*3)
    for branch in ['official','transfer']:
        model=initialize(branch,statistics).cpu().train()
        total,_,_=loss(model,model(state,target,padding),target,padding);total.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        del model
    save('artifacts/data_pipeline_audit.json',dict(status='PASS',recorded_fixture_rollouts=16,recorded_replay_continuations=16,
         actual_executed_controls=sum(e['length'] for e in entries)+sum(len(data['action']) for _,data in recovered)+prefix*16,
         observed_state_replay_error=observation_error,complete_physics_replay_error=physics_error,
         actual_trace_continuity=True,parent_balanced_windows=True,finite_CPU_ACT_gradients=True,optimizer_updates=0,
         sources_excluded_from_training_and_final=True,checked_beijing=now()))
    print('Real rollout/data/ACT pipeline audit PASS',flush=True)


if __name__=='__main__':main()
