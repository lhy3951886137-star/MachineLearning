"""Privileged local MPC: joint pose/velocity cost, contact relocation, rate bound.

Only the teacher/reference controller calls this module. Visual actor inputs
are assembled elsewhere and cannot contain these true states.
"""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
import heapq
import numpy as np
import cv2
from pymunk import Vec2d
from shapely.geometry import Point
from dp_common import Env,coverage,wrap
from diffusion_policy.env.pusht.pusht_env import pymunk_to_shapely


def restore(env,snapshot):
    env._setup();s=snapshot['state']
    env.block.angle=float(s[4]);env.block.position=tuple(s[2:4]);env.agent.position=tuple(s[:2])
    env.agent.velocity=tuple(snapshot['agent_velocity']);env.block.velocity=tuple(snapshot['block_velocity']);env.block.angular_velocity=float(snapshot['block_angular_velocity'])
    env.space.reindex_shapes_for_body(env.agent);env.space.reindex_shapes_for_body(env.block)
    env.pusher_contacts=[];env.wall_contacts=[]


def advance(env,action):
    env.pusher_contacts=[];env.wall_contacts=[]
    for _ in range(env.sim_hz//env.control_hz):
        acc=env.k_p*(action-env.agent.position)+env.k_v*(Vec2d(0,0)-env.agent.velocity)
        env.agent.velocity+=acc/env.sim_hz;env.space.step(1/env.sim_hz)


def rate(action,last,cap=20.):
    action=np.clip(np.asarray(action,float),0,512);delta=action-last
    return np.clip(last+delta*min(1.,cap/max(np.linalg.norm(delta),1e-9)),0,512)


def phi(state,prior,cov):
    e=(state[2:4]-np.array([256,256]))/20
    theta=float(wrap(state[4]-np.pi/4))/.2
    velocity=(state[2:4]-prior[2:4])/.1/40
    omega=float(wrap(state[4]-prior[4]))/.1/.4
    return float(e@e+theta*theta+.02*(velocity@velocity+omega*omega)+8*(1-cov))


def grid_path(env,target):
    # Configuration-space obstacle for a radius15 pusher; valid only for planning.
    geom=pymunk_to_shapely(env.block,env.block.shapes)
    mask=np.zeros((96,96),np.uint8)
    polys=list(geom.geoms) if hasattr(geom,'geoms') else [geom]
    for poly in polys:
        cv2.fillPoly(mask,[np.rint(np.array(poly.exterior.coords)*96/512).astype(np.int32)],1)
    mask=cv2.dilate(mask,np.ones((7,7),np.uint8));mask[:4]=1;mask[-4:]=1;mask[:,:4]=1;mask[:,-4:]=1
    start=tuple(np.clip(np.rint(np.array(env.agent.position)*96/512),4,91).astype(int))
    goal=tuple(np.clip(np.rint(np.asarray(target)*96/512),4,91).astype(int))
    # Contacting pusher centers can be inside the conservative raster dilation.
    # Connect to the nearest free center rather than isolating one cleared cell.
    yfree,xfree=np.nonzero(mask==0)
    if not len(xfree):return None
    escape=[]
    if mask[start[1],start[0]]:
        k=np.argmin((xfree-start[0])**2+(yfree-start[1])**2)
        start=(int(xfree[k]),int(yfree[k]));escape=[np.array(start)*512/96]
    if mask[goal[1],goal[0]]:
        k=np.argmin((xfree-goal[0])**2+(yfree-goal[1])**2)
        goal=(int(xfree[k]),int(yfree[k]))
    heap=[(0.,0.,start)];parent={};cost={start:0.}
    while heap:
        _,g,node=heapq.heappop(heap)
        if node==goal:break
        if g>cost[node]+1e-8:continue
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]:
            nxt=(node[0]+dx,node[1]+dy)
            if not(0<=nxt[0]<96 and 0<=nxt[1]<96) or mask[nxt[1],nxt[0]]:continue
            if dx and dy and (mask[node[1],nxt[0]] or mask[nxt[1],node[0]]):continue
            ng=g+np.hypot(dx,dy)
            if ng<cost.get(nxt,1e9):
                cost[nxt]=ng;parent[nxt]=node;heapq.heappush(heap,(ng+np.hypot(nxt[0]-goal[0],nxt[1]-goal[1]),ng,nxt))
    if goal not in cost:return None
    nodes=[goal]
    while nodes[-1]!=start:nodes.append(parent[nodes[-1]])
    points=np.array(nodes[::-1])*512/96
    path=escape+[p for p in points[::3]][1:]
    path.append(np.asarray(target,float))
    return path


def candidate_contacts(env):
    geom=pymunk_to_shapely(env.block,env.block.shapes)
    if hasattr(geom,'geoms'):
        from shapely.ops import unary_union
        # The two T rectangles may have a sub-ulp seam after rotation.
        geom=unary_union(list(geom.geoms)).buffer(1e-4)
    if hasattr(geom,'geoms'):geom=max(geom.geoms,key=lambda x:x.area)
    verts=np.asarray(geom.exterior.coords);s=env._get_obs();desired=(np.array([256,256])-s[2:4])/20
    dtheta=float(wrap(np.pi/4-s[4]))/.2;choices=[]
    for a,b in zip(verts[:-1],verts[1:]):
        edge=b-a;length=np.linalg.norm(edge)
        if length<15:continue
        normal=np.array([edge[1],-edge[0]])/length
        midpoint=(a+b)/2
        if geom.contains(Point(*(midpoint+normal))):normal=-normal
        for fraction in [.3,.7]:
            point=a+fraction*edge;approach=point+normal*22
            if np.any(approach<22) or np.any(approach>490):continue
            radius=point-np.array(env.block.local_to_world(env.block.center_of_gravity))
            force=-normal;torque=(radius[0]*force[1]-radius[1]*force[0])/60
            alignment=float(desired@force+.8*dtheta*torque)
            choices.append((alignment,approach,point-normal*15))
    return sorted(choices,key=lambda x:-x[0])[:8]


def simulate(probe,snapshot,last,waypoints,horizon,timed=False):
    restore(probe,snapshot);last=np.asarray(last,float).copy();initial=np.asarray(snapshot['state']);previous=initial.copy()
    cursor=0;first=None;predicted_next=None;effort=0.;stage_cost=0.;best_cov=coverage(probe);cov=best_cov
    best_value=float('inf');selected_cov=cov;selected_step=0
    for t in range(horizon):
        current=np.array(probe.agent.position)
        if timed:cursor=min(t//4,len(waypoints)-1)
        else:
            while cursor<len(waypoints)-1 and np.linalg.norm(current-waypoints[cursor])<8:cursor+=1
        command=rate(waypoints[cursor],last)
        if first is None:first=command.copy()
        effort+=np.linalg.norm(command-last)**2/400;last=command
        advance(probe,command);state=probe._get_obs();cov=coverage(probe);best_cov=max(best_cov,cov)
        if predicted_next is None:predicted_next=probe.snapshot()
        cost=phi(state,previous,cov);stage_cost+=cost;previous=state.copy()
        value=cost+.03*stage_cost/(t+1)+.0005*effort+.0002*(t+1)
        if cov>.95:value-=5.
        if value<best_value:best_value=value;selected_cov=cov;selected_step=t+1
        if cov>.95:break
    return float(best_value),first,predicted_next,dict(predicted_terminal_coverage=selected_cov,predicted_peak_coverage=best_cov,predicted_steps=selected_step,simulated_steps=t+1)


def plan_task(task):
    snapshot=task['snapshot'];last=np.asarray(task['previous_command'],float);act=np.asarray(task['DP_action'],float)
    env=Env(legacy=True,render_action=False,render_size=96);probe=Env(legacy=True,render_action=False,render_size=96)
    restore(env,snapshot);state=env._get_obs();agent=state[:2];cov=coverage(env)
    rng=np.random.default_rng(task.get('rng_seed',20261103))
    proposals=[]
    # Joint pose correction and small contact pushes; no independent x/theta phases.
    desired=np.array([256,256])-state[2:4];angle=float(wrap(np.pi/4-state[4]));radius=agent-state[2:4]
    drive=desired+.35*angle*np.array([-radius[1],radius[0]])
    if np.linalg.norm(drive)>12:drive*=12/np.linalg.norm(drive)
    for target in [agent,agent-np.asarray(snapshot['agent_velocity'])*.1,last,np.clip(act,agent-64,agent+64),agent+drive]:proposals.append(([target],8))
    for length in [.5,1,2,5,10,20]:
        for theta in np.linspace(0,2*np.pi,8,endpoint=False):proposals.append(([agent+length*np.array([np.cos(theta),np.sin(theta)])],8))
    # Explicit relocations around the expanded T geometry escape contact-side minima.
    contact_paths=0
    for _,approach,push in candidate_contacts(env):
        path=grid_path(env,approach)
        if path:
            points=np.vstack([agent,np.asarray(path)])
            length=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
            # Include time to go around the T before evaluating the corrective push.
            horizon=int(np.clip(np.ceil(length/6)+16,32,96))
            normal=(approach-push)/37
            for stroke in [1.,4.,12.]:
                endpoint=approach-normal*(7+stroke)
                proposals.append((path+[endpoint],horizon))
            contact_paths+=1
    best=(float('inf'),None,None,None)
    for points,horizon in proposals:
        trial=simulate(probe,snapshot,last,points,horizon)
        if trial[0]<best[0]:best=trial
    # Sample short multi-target action sequences around the best first command.
    mean=np.tile(best[1],(3,1));sigma=10.
    for iteration in range(2):
        trials=[]
        for sample in rng.normal(mean,sigma,size=(12,3,2)):
            # Three piecewise-constant waypoints; shared receding-horizon first action.
            points=np.clip(sample,agent-60,agent+60)
            trial=simulate(probe,snapshot,last,list(points),12,timed=True);trials.append((trial[0],points))
            if trial[0]<best[0]:best=trial
        elite=np.stack([x[1] for x in sorted(trials,key=lambda x:x[0])[:4]])
        mean=elite.mean(0);sigma=max(1.,float(elite.std(0).mean()))
    result=dict(action_xy=best[1].tolist(),joint_cost=best[0],predicted_next_snapshot=best[2],**best[3],
        current_coverage=cov,teacher='joint pose/velocity contact-aware receding-horizon simulator MPC',candidate_count=len(proposals)+24,contact_paths=contact_paths)
    env.close();probe.close();return result
