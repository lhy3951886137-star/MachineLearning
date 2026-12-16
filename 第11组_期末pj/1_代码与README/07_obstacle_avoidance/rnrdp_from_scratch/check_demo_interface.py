"""Check observation semantics by restoring recorded physical demonstration states."""
from rnr_core import ROOT,dump
from evaluate_rnrdp import harness
import h5py
import numpy as np
import torch
from mani_skill.utils.structs import Pose


@torch.inference_mode()
def main():
    module=harness();env=module.make_environment(1,native=True);u=env.unwrapped
    rows=[];observation_reconstructions=[]
    try:
        u.reset(seed=[961116014],options={'reconfigure':True})
        with h5py.File(ROOT/'data/trajectory.state.pd_ee_delta_pose.cpu.h5','r') as source:
            for name,index in [('traj_0',0),('traj_0',50),('traj_1',0),('traj_1',50)]:
                def read(group):
                    return {key:read(value) if isinstance(value,h5py.Group) else torch.as_tensor(value[index:index+1],device='cuda') for key,value in group.items()}
                state=read(source[name]['env_states'])
                u.set_state_dict(state)
                u.scene._gpu_apply_all();u.scene.px.gpu_update_articulation_kinematics();u.scene._gpu_fetch_all()
                actual=u.get_obs().cpu().numpy()[0];expected=source[name]['obs'][index]
                delta=np.abs(actual-expected)
                rows.append({'trajectory':name,'step':index,'maximum_observation_error':float(delta.max()),
                             'mean_observation_error':float(delta.mean()),'dimension':len(actual),
                             'different_indices':np.flatnonzero(delta>1e-3).tolist(),
                             'actual_state':actual.tolist(),'recorded_observation':expected.tolist()})
                if index==0:
                    # Validate the observation itself separately from the recorder's env_states[0].
                    value=torch.as_tensor(expected[None],device='cuda')
                    u.agent.robot.set_qpos(value[:,:7]);u.agent.robot.set_qvel(value[:,7:14])
                    u.tee.set_pose(Pose.create_from_pq(p=value[:,24:27],q=value[:,27:31]))
                    u.goal_tee.set_pose(Pose.create_from_pq(p=value[:,21:24],q=u.goal_tee.pose.q))
                    u.scene._gpu_apply_all();u.scene.px.gpu_update_articulation_kinematics();u.scene._gpu_fetch_all()
                    restored=u.get_obs().cpu().numpy()[0]
                    observation_reconstructions.append({'trajectory':name,'step':index,
                        'maximum_error':float(np.abs(restored-expected).max())})
        maximum=max(row['maximum_observation_error'] for row in rows)
        semantic_maximum=max([row['maximum_observation_error'] for row in rows if row['step']>0]
                             +[row['maximum_error'] for row in observation_reconstructions])
        status='CHECK_REQUIRED' if semantic_maximum>=1e-3 else 'PASS_WITH_ARCHIVED_INITIAL_STATE_DISCREPANCY' if maximum>=1e-3 else 'PASS'
        dump(ROOT/'demo_state_roundtrip.json',{'status':status,
            'method':'restore recorded actors/articulation and compare current native State observation',
            'maximum_archived_state_error':maximum,'maximum_observation_semantics_error':semantic_maximum,
            'initial_observation_reconstructions':observation_reconstructions,'cases':rows,
            'note':'Training uses original obs/actions, not archived env_states; no demonstration arrays modified.'})
        print(status,'semantics_maximum_error',semantic_maximum,flush=True)
    finally:env.close()


if __name__=='__main__':main()
