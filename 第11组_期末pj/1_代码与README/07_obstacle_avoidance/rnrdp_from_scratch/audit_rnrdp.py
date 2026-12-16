from pathlib import Path
import time
import numpy as np
import torch
from rnr_core import ROOT,default_config,runtime,make_agent,official_objects,cached_windows,RNRPolicy,dump,sha


def main():
    runtime(training=True)
    config=default_config()
    states,actions,info=cached_windows(config)
    agent=make_agent(config)
    agent.eval()
    scope=official_objects(config)
    class FixedHistoryEnvironment:
        def __init__(self,observations):self.observations=observations;self.recorded=[];self.index=0
        def history(self):
            j=self.index
            return np.stack([self.observations[max(0,j-1)],self.observations[j]],axis=1)
        def reset(self):self.index=0;return self.history(),{}
        def step(self,action):
            self.recorded.append(action[:,0].copy());self.index+=1
            info={}
            if self.index==8:
                info={'_final_info':np.ones(10,dtype=bool),'final_info':[
                    {'episode':{'return':0.,'episode_len':8,'success_once':True}} for _ in range(10)]}
            return self.history(),np.zeros(10),np.zeros(10,dtype=bool),np.zeros(10,dtype=bool),info
    histories=states[torch.arange(90,device='cuda')*37,1].reshape(9,10,31).cpu().numpy()
    env=FixedHistoryEnvironment(histories)
    with torch.inference_mode():
        torch.manual_seed(661116)
        scope['evaluate_rnrdp'](10,agent,env,torch.device('cuda'),'laddering',1)
        expected=np.asarray(env.recorded)
        policy=RNRPolicy(agent=agent,config=config)
        torch.manual_seed(661116);policy.reset(10,8)
        actual=np.asarray([policy.action(torch.as_tensor(histories[i],device='cuda'),i)[0].cpu().numpy() for i in range(8)])
    error=float(np.abs(expected-actual).max())
    assert error<=1e-6,error
    # A separate disposable model checks a real forward/backward update and the memory budget.
    train=make_agent(config)
    optimizer=torch.optim.AdamW(train.parameters(),lr=1e-4,betas=(.95,.999),weight_decay=1e-6)
    latencies=[];losses=[]
    for i in range(50):
        batch=torch.randint(len(states),(1024,),device='cuda')
        torch.cuda.synchronize();begin=time.monotonic()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=train.compute_loss(states[batch],actions[batch])
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        torch.cuda.synchronize();latencies.append(time.monotonic()-begin);losses.append(float(loss))
    result={'status':'PASS','dataset':info,'inference_compared_actions':list(expected.shape),
            'maximum_action_error_vs_unmodified_official_rollout':error,'benchmark_updates':50,
            'benchmark_start_loss':losses[0],'benchmark_end_loss':losses[-1],
            'training_update_median_seconds':float(np.median(latencies[10:])),
            'max_memory_allocated_bytes':torch.cuda.max_memory_allocated(),
            'training_precision':config['precision'],
            'official_agent_sha256':sha(ROOT/'vendor/rnrdp/rnrdp/bc_rnrdp_state_ms3.py'),
            'benchmark_weights_discarded_before_formal_training':True}
    dump(ROOT/'interface_and_training_audit.json',result)
    print(result,flush=True)


if __name__=='__main__':main()
