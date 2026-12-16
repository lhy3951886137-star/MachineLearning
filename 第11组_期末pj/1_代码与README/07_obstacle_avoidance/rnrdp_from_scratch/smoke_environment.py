from rnr_core import ROOT,default_config,make_agent,RNRPolicy,dump
from evaluate_rnrdp import harness
import numpy as np
import torch


@torch.inference_mode()
def main():
    module=harness();config=default_config();policy=RNRPolicy(agent=make_agent(config),config=config)
    output=ROOT/'preflight_physics';output.mkdir(exist_ok=True)
    rows,stats=module.rollout_batch(policy,[961116010,961116011],40,0,output,smoke=True)
    env=module.make_environment(2,native=True);u=env.unwrapped
    try:
        obs,info=u.reset(seed=[961116012,961116013],options={'reconfigure':True})
        assert obs.shape==(2,31);policy.reset(2,10)
        for i in range(10):
            action,_=policy.action(obs,i);obs,*_=u.step(action.clamp(-1,1))
            assert torch.isfinite(obs).all()
    finally:env.close()
    dump(ROOT/'physics_interface_audit.json',{'status':'PASS','obstacle_episodes':rows,
        'native_steps_checked':10,'statistics':stats,'random_policy_only':True,
        'preflight_seeds_disjoint_from_validation_and_final_test':True})
    print('Native and obstacle physics interfaces PASS',flush=True)


if __name__=='__main__':main()
