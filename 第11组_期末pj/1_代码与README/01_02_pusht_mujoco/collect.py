"""Feedback contact expert; only successful physical rollouts enter the dataset."""
import argparse,json,time
from pathlib import Path
import numpy as np
from shapely.geometry import Point, LineString, Polygon
from push_t_env import make_env,rotation,VERTICES,STEP,ROOT

class Expert:
    def __init__(self):
        self.contact=None
        self.remaining=0
        self.stage='approach'

    def action(self,env):
        p,a=env.pose(); xy=env.xy(); R=rotation(a)
        delta=env.goal[:2]-p[:2]
        angle=np.arctan2(np.sin(env.goal[2]-a),np.cos(env.goal[2]-a))
        if self.contact is None or self.remaining<=0:
            # Point contacts on all eight exterior edges, evaluated using a
            # quasi-static planar wrench. The rollout itself uses MuJoCo.
            desired=np.r_[delta/.06, angle*.9]
            com=np.array([0.,.0107142857])
            candidates=[]
            clearance=Polygon(VERTICES@R.T+p[:2]).buffer(.015,join_style=2)
            for v1,v2 in zip(VERTICES,np.roll(VERTICES,-1,axis=0)):
                tangent=(v2-v1)/np.linalg.norm(v2-v1)
                normal=np.array([-tangent[1],tangent[0]])
                for f in np.linspace(.1,.9,9):
                    local=v1+(v2-v1)*f
                    world=p[:2]+R@local
                    inward=R@normal
                    if clearance.contains(Point(world-inward*.017)):continue
                    arm=R@(local-com)
                    twist=np.r_[inward,np.cross(arm,inward)/.035]
                    score=float(desired@twist/(np.linalg.norm(twist)+1e-6))
                    # Prefer short safe repositions when wrenches are similar.
                    score-=.025*np.linalg.norm(world-xy)
                    candidates.append((score,local,normal))
            _,self.contact,self.normal=max(candidates,key=lambda x:x[0])
            self.remaining=20 if np.linalg.norm(delta)>.015 else 12
            self.stage='approach'
        contact=p[:2]+R@self.contact
        inward=R@self.normal
        approach=contact-inward*.017
        if self.stage=='approach':
            if np.linalg.norm(xy-approach)<.004:
                self.stage='push'
            else:
                # Route around an inflated footprint using a visibility graph.
                obstacle=Polygon(VERTICES@R.T+p[:2]).buffer(.014,join_style=2)
                target=approach
                if LineString([xy,target]).intersects(obstacle):
                    vertices=np.array(obstacle.exterior.coords)[:-1]
                    nodes=[xy,target,*vertices]
                    distances=[float('inf')]*len(nodes); distances[0]=0
                    previous={}; visited=set()
                    for _ in nodes:
                        u=min((i for i in range(len(nodes)) if i not in visited),key=lambda i:distances[i])
                        if not np.isfinite(distances[u]) or u==1: break
                        visited.add(u)
                        for v in range(1,len(nodes)):
                            if v in visited or v==u: continue
                            line=LineString([nodes[u],nodes[v]])
                            if line.intersects(obstacle.buffer(-.0002)): continue
                            cost=distances[u]+np.linalg.norm(np.asarray(nodes[u])-nodes[v])
                            if cost<distances[v]: distances[v]=cost; previous[v]=u
                    if 1 in previous:
                        v=1
                        while previous[v]!=0: v=previous[v]
                        target=np.asarray(nodes[v])
                    else:
                        # The pusher may already touch the inflated obstacle.
                        radial=xy-(p[:2]+R@np.array([0,.0107]))
                        target=xy+radial/(np.linalg.norm(radial)+1e-6)*.02
                return np.clip((target-xy)/STEP*.8,-1,1)
        self.remaining-=1
        depth=float(np.clip(np.linalg.norm(delta)*.3+abs(angle)*.008,.001,.009))
        target=contact+inward*depth
        return np.clip((target-xy)/STEP*.7,-.8,.8)

def rollout(env,seed,images=False,difficulty='translation'):
    env.reset_task(seed,difficulty)
    expert=Expert(); states=[]; actions=[]; frames=[]; metrics=[]
    for t in range(600):
        m=env.metrics()
        if m['coverage']>=.95 and t>5: break
        state=env.state_vector(); action=expert.action(env)
        states.append(state); actions.append(action)
        if images: frames.append(env.sim.render(128,128,camera_name='birdview')[::-1].copy())
        env.move(action); metrics.append(env.metrics())
        if metrics[-1]['z']<.79 or metrics[-1]['tilt']>.2 or abs(env.pose()[0][0])>.3 or abs(env.pose()[0][1])>.3: break
    return dict(seed=seed,states=np.asarray(states,dtype=np.float32),actions=np.asarray(actions,dtype=np.float32),images=np.asarray(frames,dtype=np.uint8),metrics=metrics,success=bool(env.metrics()['coverage']>=.95 and max(m['tilt'] for m in metrics)<.2),final=env.metrics())

def replay(env,episode):
    env.reset_task(episode['seed'])
    errors=[]
    for state,action in zip(episode['states'],episode['actions']):
        errors.append(float(np.max(np.abs(env.state_vector()-state))))
        env.move(action)
    return dict(seed=episode['seed'],max_state_error=max(errors),success=bool(env.metrics()['coverage']>=.95),final=env.metrics())

def collect(count=150,images=False):
    out=ROOT/'data'; out.mkdir(exist_ok=True)
    env=make_env(images); start=time.monotonic(); accepted=len(list(out.glob('episode_*.npz')))
    replays=json.loads((out/'replay_audit.json').read_text()) if (out/'replay_audit.json').exists() else []
    first_seed=10000
    if (out/'attempts.jsonl').exists():
        rows=(out/'attempts.jsonl').read_text().strip().splitlines()
        if rows:first_seed=json.loads(rows[-1])['seed']+1
    for seed in range(first_seed,10000+count*8):
        if (ROOT/'STOP_REQUESTED').exists():env.close();return
        if accepted>=count:break
        episode=rollout(env,seed,images)
        row=dict(seed=seed,success=episode['success'],frames=len(episode['actions']),accepted=accepted,seconds=time.monotonic()-start,**episode['final'])
        print(json.dumps(row),flush=True)
        with (out/'attempts.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        if not episode['success']: continue
        if accepted<5:
            check=replay(env,episode); replays.append(check)
            (out/'replay_audit.json').write_text(json.dumps(replays,indent=2))
            if not check['success'] or check['max_state_error']>1e-5:
                raise RuntimeError(f'Action replay failed: {check}')
        path=out/f'episode_{accepted:04d}.npz'
        temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as f:
            np.savez_compressed(f,seed=seed,states=episode['states'],actions=episode['actions'],images=episode['images'])
        temporary.replace(path)
        accepted+=1
        (out/'status.json').write_text(json.dumps(dict(accepted=accepted,target=count,seed=seed,seconds=time.monotonic()-start)))
        if accepted>=count: break
    env.close()
    if accepted<count: raise RuntimeError(f'Only {accepted}/{count} accepted; inspect expert')
    (out/'complete.json').write_text(json.dumps(dict(episodes=accepted,images=images,difficulty='translation: 4.5-9cm displacement, +/-0.12rad angle, randomized goal XY',replays=replays)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=150);p.add_argument('--images',action='store_true');p.add_argument('--probe',action='store_true');args=p.parse_args()
    if args.probe:
        env=make_env(False)
        for seed in range(10000,10003):
            e=rollout(env,seed)
            print(json.dumps(dict(seed=seed,success=e['success'],frames=len(e['actions']),final=e['final'],check=replay(env,e))),flush=True)
            np.savez(ROOT/f'probe_{seed}.npz',states=e['states'],actions=e['actions'])
        env.close()
    else: collect(args.count,args.images)
