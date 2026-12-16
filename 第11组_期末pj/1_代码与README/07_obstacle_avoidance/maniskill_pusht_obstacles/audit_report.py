"""CPU-only checks of metric indices, scaling and interval/alias semantics."""
import numpy as np
from report import episode_metrics,wilson
from common import save,now

def main():
    states=np.zeros((4,43),np.float32);states[:,27]=1
    states[:,14]=[0,.01,0,.01]
    post=states.copy()
    yaw=np.arange(1,5)*.05
    post[:,27]=np.cos(yaw/2);post[:,30]=np.sin(yaw/2)
    meta=dict(summary=dict(seed=0,steps=4),prefix_coverage=.5,inference_batch_size=20,batch_inference_latencies_ms=[2,4],batch_wall_seconds=1)
    z=dict(state_pre=states,state_post=post,action=np.array([[0,0,0],[1,0,0],[0,0,0],[0,0,0]],np.float32),coverage=np.array([.6,.4,.5,.3]))
    result=episode_metrics(meta,z)
    assert result['tcp_direction_reversals']==2
    assert np.isclose(result['command_total_variation_m'],.2)
    assert np.isclose(result['coverage_cumulative_drop'],.4)
    assert result['estimated_T_angular_velocity_total_variation_rad_s']<1e-5
    assert np.isclose(result['inference_ms_per_environment_decision'],.15)
    assert np.isclose(result['command_total_variation_m_per100controls'],5)
    assert 0<=wilson(0,100)[0]<wilson(0,100)[1]<1
    assert 0<wilson(100,100)[0]<wilson(100,100)[1]<=1.00000001
    save('artifacts/report_logic_audit.json',dict(status='PASS',CPU_only=True,synthetic_metric_scaling_and_indices=True,
        binary_interval_extremes=True,optimizer_updates=0,final_layouts_used=0,checked_beijing=now()))
    print('Report metric logic PASS')

if __name__=='__main__':main()
