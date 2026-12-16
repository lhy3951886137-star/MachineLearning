"""Controlled low-speed contact pulses; report measured motion, not friction lore."""
import numpy as np
from push_t_env import make_env as old_env
from precision_env import make_env as new_env,R4
from round2_common import save_json

def pulses(factory,scale,effective):
    env=factory(False);rows=[]
    try:
        for command in [.05,.1,.2,.4]:
            env.reset_task(12345)
            center=np.array([-.02,0.])
            env.sim.data.set_joint_qpos(env.cube.joints[0],np.r_[center,.817,1.,0.,0.,0.]);env.sim.data.qvel[:]=0;env.sim.forward()
            com=env.sim.model.body_ipos[env.cube_body_id,:2]
            target=center+[-.015*scale-.008,com[1]]
            for _ in range(1000):
                env.move(np.clip((target-env.xy())/effective,-1,1))
                if np.linalg.norm(target-env.xy())<.00015:break
            object_ids={env.sim.model.geom_name2id(n) for n in env.cube.contact_geoms}
            rod_ids={env.sim.model.geom_name2id(n) for n in env.sim.model.geom_names if n.endswith('_rod')}
            def touching():
                return any((c.geom1 in object_ids and c.geom2 in rod_ids) or (c.geom2 in object_ids and c.geom1 in rod_ids) for c in env.sim.data.contact[:env.sim.data.ncon])
            for _ in range(100):
                if touching():break
                env.move(np.array([.1,0.]))
            contact_at_start=touching()
            for _ in range(5):env.move(np.zeros(2))
            start=env.pose()[0][:2].copy();samples=[]
            for t in range(5):
                p=env.pose()[0][:2].copy();ee=env.xy();env.move(np.array([command,0.],np.float32));q=env.pose()[0][:2]
                samples.append(dict(t=t,commanded_eef_increment_mm=command*effective*1000,actual_eef_dx_mm=float((env.xy()[0]-ee[0])*1000),object_dx_mm=float((q[0]-p[0])*1000),object_motion_mm=float(np.linalg.norm(q-p)*1000),contacts=int(env.sim.data.ncon),tilt=env.metrics()['tilt']))
            rows.append(dict(command=command,contact_at_start=contact_at_start,total_object_motion_mm=float(np.linalg.norm(env.pose()[0][:2]-start)*1000),maximum_single_step_object_motion_mm=max(s['object_motion_mm'] for s in samples),samples=samples))
    finally:env.close()
    return rows

def run():
    result=dict(old=pulses(old_env,1.,.01),precision=pulses(new_env,1.25,.004),scope='Five-step pulses in one controlled contact configuration. This cannot rule out stick-slip across all poses. MuJoCo friction coefficients are sliding/torsional/rolling, not separate static/dynamic settings.')
    result['precision_pulses_safe']=all(row['contact_at_start'] for row in result['precision']) and all(s['tilt']<.2 and s['object_motion_mm']<2 for row in result['precision'] for s in row['samples']) and any(row['total_object_motion_mm']>.01 for row in result['precision'])
    save_json(R4/'audit/micro_push_response.json',result)
    print(result,flush=True)
    if not result['precision_pulses_safe']:raise RuntimeError('Precision micro push shows >2mm step or tipping; inspect before collection')
    return result

if __name__=='__main__':run()
