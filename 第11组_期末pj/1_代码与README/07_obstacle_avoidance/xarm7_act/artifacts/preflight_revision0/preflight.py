"""Development-only smoke layouts, before any training or independent evaluation."""
import time
import numpy as np
import imageio.v3 as iio
from common import ROOT,init_torch,save,beijing
from environment import ArmEnv
from expert import plan


def physics():
    init_torch();env=ArmEnv();cases=[]
    try:
        print(dict(stage='model_loaded',nq=env.model.nq,nu=env.model.nu,geoms=env.model.ngeom,home_tcp=env.data.site_xpos[env.tcp].tolist()),flush=True)
        for i,obstacles in enumerate([False,True,True]):
            seed=1999000+i;started=time.time();obs=env.reset(seed,obstacles)
            iio.imwrite(ROOT/'artifacts'/f'preflight_{seed}.png',np.concatenate(list(obs['images']),axis=1))
            cmds,stats=plan(env,seed);collision=False;last=None
            for command in cmds+[cmds[-1]]*35:
                _,last=env.step(command,images=False);collision|=last['obstacle_collision'] or last['self_collision']
                if last['success']:break
            row=dict(seed=seed,obstacles=obstacles,layout=env.layout,expert=stats,result=last,any_collision=collision,seconds=time.time()-started)
            cases.append(row);save(ROOT/'artifacts/preflight_physics.json',dict(cases=cases,checked_beijing=beijing()))
            print(row,flush=True)
        assert all(c['result']['success'] and not c['any_collision'] for c in cases)
        save(ROOT/'artifacts/physics_interface_audit.json',dict(status='PASS',cases=cases,optimizer_steps=0,smoke_seeds=[1999000,1999001,1999002],actual_MuJoCo_execution=True))
    finally:env.close()


if __name__=='__main__':physics()
