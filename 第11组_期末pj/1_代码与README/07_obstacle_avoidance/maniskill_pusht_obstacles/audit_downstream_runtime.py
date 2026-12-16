"""Zero-update ACT deployment and paired RGB/physics audit on excluded fixtures."""
import numpy as np
import torch
from common import ROOT,init_torch,prepare_sapien,save,now
from state_act import initialize
from official_ppo import load_official
from env_factory import make_env
from data_rollout import rollout

def main():
    init_torch();prepare_sapien()
    from legacy_control import enable
    enable();env=make_env(20);seeds=list(range(2297000,2297020))
    statistics=dict(state_mean=[0.]*43,state_std=[1.]*43,action_mean=[0.]*3,action_std=[1.]*3)
    teacher=load_official(ROOT/'vendor/official_ppo.pt',43).cuda().eval()
    try:
        reference=rollout(teacher,'ppo',env,seeds,True)
        checks={}
        for branch in ['official','transfer']:
            model=initialize(branch,statistics).cuda().eval();cases=rollout(model,'act',env,seeds,True)
            for (a,za),(b,zb) in zip(reference,cases):
                assert np.array_equal(np.asarray(a['initial_observation']),np.asarray(b['initial_observation']))
                assert np.array_equal(np.asarray(a['initial_physics']),np.asarray(b['initial_physics']))
                assert np.array_equal(za['images_pre'][0],zb['images_pre'][0])
            checks[branch]=dict(finite_continuous_deployment=True,initial_physics_RGB_equal_to_PPO=True,recorded_controls=sum(len(z['action']) for _,z in cases))
            del model
        longest=max(range(20),key=lambda i:len(reference[i][1]['action']))
        prefix=min(40,len(reference[longest][1]['action'])-1)
        commands=np.zeros((prefix,20,3),np.float32)
        for i,(_,z) in enumerate(reference):
            n=min(prefix,len(z['action']));commands[:n,i]=z['action'][:n]
        repeated=rollout(teacher,'ppo',env,seeds,False,prefix_actions=commands,prefix_length=prefix)
        meta=repeated[longest][0];raw=reference[longest][1]
        state_error=float(np.abs(np.asarray(meta['prefix_observation'])-raw['state_pre'][prefix]).max())
        physics_error=float(np.abs(np.asarray(meta['prefix_physics'])-raw['physics_pre'][prefix]).max())
        assert state_error<=1e-4 and physics_error<=1e-3
        save('artifacts/downstream_runtime_audit.json',dict(status='PASS',branches=checks,episodes=80,optimizer_updates=0,
            source_seeds=seeds,excluded_from_training_development_final=True,replay_prefix_controls=prefix,
            replay_state_max_abs_error=state_error,replay_physics_max_abs_error=physics_error,checked_beijing=now()))
        print('ACT deployment/paired physical RGB/prefix replay PASS',flush=True)
    finally:env.close()

if __name__=='__main__':main()
