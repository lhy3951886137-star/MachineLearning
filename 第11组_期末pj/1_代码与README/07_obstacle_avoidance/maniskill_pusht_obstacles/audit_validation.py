"""Regression: two repeated PPO validation resets must leave mutable physics tensors."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','2')
os.environ.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID')
import numpy as np
import torch
from common import ROOT,init_torch,prepare_sapien,save,now
from official_ppo import load_official
from env_factory import make_env
from train_ppo import evaluate


def main():
    init_torch();prepare_sapien()
    from legacy_control import enable
    enable()
    model=load_official(ROOT/'vendor/official_ppo.pt',43).cuda().eval();env=make_env(40)
    try:
        a,states_a=evaluate(model,env,list(range(2320000,2320040)))
        assert not env.unwrapped.peak_contact_impulse.is_inference()
        b,states_b=evaluate(model,env,list(range(2320000,2320040)))
        np.savez_compressed(ROOT/'preflight/validation_reset_diagnostic.npz',first=states_a,second=states_b)
        print('Reset errors per dimension',np.abs(states_a-states_b).max(axis=0).tolist(),a,b,flush=True)
        assert np.array_equal(states_a,states_b)
        assert a==b,(a,b)
        save('artifacts/validation_regression_audit.json',dict(status='PASS',evaluated_episodes=80,first=a,second=b,identical_initial_states=True,
             mutable_physics_tensors=True,optimizer_updates=0,learning_protocol_changed=False,checked_beijing=now()))
        print('Repeated40-episode validation regression PASS',a,flush=True)
    finally:env.close()


if __name__=='__main__':main()
