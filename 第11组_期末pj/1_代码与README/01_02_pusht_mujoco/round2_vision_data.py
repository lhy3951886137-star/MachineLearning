"""Render recovery observations by exact command replay after the state gate."""
import json
import numpy as np
from push_t_env import make_env
from round2_common import ROOT,R2,atomic_npz,save_json

def prepare():
    manifest=json.loads((R2/'recovery/complete.json').read_text())
    out=R2/'recovery_rgb';out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return
    env=make_env(True);rows=[]
    try:
        for e in manifest['episodes']:
            path=out/e['file']
            if path.exists():rows.append(dict(file=e['file'],reused=True));continue
            with np.load(R2/'recovery'/e['file']) as d:data={k:d[k] for k in d.files}
            env.reset_task(int(data['seed']))
            for action in data['prefix_actions']:env.move(action)
            frames=[];error=0.
            for raw,action in zip(data['states'],data['actions']):
                if (ROOT/'STOP_REQUESTED').exists():raise InterruptedError('Stop requested')
                error=max(error,float(np.max(abs(env.state_vector()-raw))))
                frames.append(env.sim.render(128,128,camera_name='birdview')[::-1].copy());env.move(action)
            if error>1e-5 or env.metrics()['coverage']<.97:raise RuntimeError(f'RGB recovery replay failed {e["file"]}: {error}')
            atomic_npz(path,images=np.asarray(frames,np.uint8))
            rows.append(dict(file=e['file'],max_state_error=error,coverage=env.metrics()['coverage']))
            save_json(out/'status.json',dict(completed=len(rows),target=len(manifest['episodes'])))
    finally:env.close()
    save_json(out/'complete.json',dict(episodes=rows))
