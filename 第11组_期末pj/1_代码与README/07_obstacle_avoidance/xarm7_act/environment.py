"""Actual MuJoCo xArm7 dynamics, full imported collision meshes, three fixed cubes."""
import os
os.environ.setdefault('MUJOCO_GL','glfw' if os.name=='nt' else 'egl')
if os.name!='nt':
    os.environ.setdefault('MUJOCO_EGL_DEVICE_ID','0')
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from common import ROOT


def fmt(a):return ' '.join(str(float(x)) for x in a)


def camera_axes(eye,target):
    z=np.asarray(eye)-target;z/=np.linalg.norm(z)
    x=np.cross([0.,0.,1.],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    return fmt(np.r_[x,y])


def scene_xml():
    source=ROOT/'vendor/ufactory_xarm7/xarm7.xml';root=ET.parse(source).getroot()
    root.find('compiler').set('meshdir',str(source.parent/'assets'))
    root.find('option').set('timestep','.002')
    world=root.find('worldbody')
    ET.SubElement(world,'geom',name='floor',type='plane',size='2 2 .1',rgba='.75 .78 .82 1')
    ET.SubElement(world,'light',pos='.4 -.7 1.8',dir='0 0 -1',diffuse='.8 .8 .8')
    ET.SubElement(world,'light',pos='-.6 .5 1.5',dir='0 0 -1',diffuse='.5 .5 .5')
    for i,g in enumerate(list(world.iter('geom'))):
        if g.get('name')!='floor':g.set('name',f'robot_geom_{i}')
    for i,eye in enumerate([[1.2,-1.15,1.0],[-.7,-1.0,.9]]):
        ET.SubElement(world,'camera',name=['front','side'][i],pos=fmt(eye),xyaxes=camera_axes(eye,np.array([.32,0.,.42])),fovy='47')
    for i,color in enumerate(['.9 .18 .12 1','.15 .35 .9 1','.9 .65 .12 1']):
        b=ET.SubElement(world,'body',name=f'obstacle_{i}',mocap='true',pos=f'{4+i} 4 4')
        ET.SubElement(b,'geom',name=f'obstacle_geom_{i}',type='box',size='.05 .05 .05',rgba=color,margin='0',gap='0')
    b=ET.SubElement(world,'body',name='goal_marker',mocap='true',pos='.4 0 .4')
    ET.SubElement(b,'geom',name='goal_visual',type='sphere',size='.018',rgba='.1 .9 .3 .7',contype='0',conaffinity='0')
    visual=ET.SubElement(root,'visual');ET.SubElement(visual,'global',offwidth='128',offheight='128')
    return ET.tostring(root,encoding='unicode')


class ArmEnv:
    def __init__(self,render=True):
        self.model=mj.MjModel.from_xml_string(scene_xml());self.data=mj.MjData(self.model);self.plan_data=mj.MjData(self.model)
        self.joints=np.array([mj.mj_name2id(self.model,mj.mjtObj.mjOBJ_JOINT,f'joint{i}') for i in range(1,8)])
        self.qadr=self.model.jnt_qposadr[self.joints];self.vadr=self.model.jnt_dofadr[self.joints]
        self.lower=np.maximum(self.model.jnt_range[self.joints,0],-np.pi)
        self.upper=np.minimum(self.model.jnt_range[self.joints,1],np.pi)
        self.home=np.array([0.,-.247,0.,.909,0.,1.15644,0.])
        self.tcp=mj.mj_name2id(self.model,mj.mjtObj.mjOBJ_SITE,'link_tcp')
        self.obstacle_ids=[mj.mj_name2id(self.model,mj.mjtObj.mjOBJ_GEOM,f'obstacle_geom_{i}') for i in range(3)]
        self.obs_mocap=[int(self.model.body_mocapid[mj.mj_name2id(self.model,mj.mjtObj.mjOBJ_BODY,f'obstacle_{i}')]) for i in range(3)]
        self.goal_mocap=int(self.model.body_mocapid[mj.mj_name2id(self.model,mj.mjtObj.mjOBJ_BODY,'goal_marker')])
        self.floor=mj.mj_name2id(self.model,mj.mjtObj.mjOBJ_GEOM,'floor')
        self.robot=set(i for i in range(self.model.ngeom) if (mj.mj_id2name(self.model,mj.mjtObj.mjOBJ_GEOM,i) or '').startswith('robot_geom') and self.model.geom_contype[i])
        gripper=mj.mj_name2id(self.model,mj.mjtObj.mjOBJ_BODY,'xarm_gripper_base_link');hand={gripper}
        for i in range(self.model.nbody):
            if int(self.model.body_parentid[i]) in hand:hand.add(i)
        self.hand_geoms={i for i in self.robot if int(self.model.geom_bodyid[i]) in hand}
        self.renderer=mj.Renderer(self.model,height=128,width=128) if render else None
        self.layout=None;self.goal=None;self.last_ctrl=self.home.copy();self.hold=0;self.steps=0
        mj.mj_resetDataKeyframe(self.model,self.data,0);mj.mj_forward(self.model,self.data)

    def close(self):
        if self.renderer:self.renderer.close();self.renderer=None

    def set_layout(self,layout):
        self.layout=layout;self.goal=np.asarray(layout['goal'],float)
        for i,mid in enumerate(self.obs_mocap):
            self.data.mocap_pos[mid]=layout['boxes'][i]['position']
            yaw=layout['boxes'][i]['yaw'];self.data.mocap_quat[mid]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
        self.data.mocap_pos[self.goal_mocap]=self.goal
        self.plan_data.mocap_pos[:]=self.data.mocap_pos;self.plan_data.mocap_quat[:]=self.data.mocap_quat
        mj.mj_forward(self.model,self.data)

    def fk(self,q,collision=True):
        self.plan_data.qpos[:]=self.data.qpos;self.plan_data.qpos[self.qadr]=q;self.plan_data.qvel[:]=0
        mj.mj_kinematics(self.model,self.plan_data);mj.mj_comPos(self.model,self.plan_data)
        if collision:mj.mj_collision(self.model,self.plan_data)
        return self.plan_data.site_xpos[self.tcp].copy()

    def obstacle_clearance(self,data):
        minimum=.05
        for a in self.robot:
            for b in self.obstacle_ids:
                if np.linalg.norm(data.geom_xpos[a]-data.geom_xpos[b])>self.model.geom_rbound[a]+self.model.geom_rbound[b]+minimum:continue
                minimum=min(minimum,float(mj.mj_geomDistance(self.model,data,a,b,minimum,None)))
        return minimum

    def contact_metrics(self,data=None,clearance=0.,exact_clearance=True):
        d=self.data if data is None else data;obstacle=False;selfhit=False;minimum=.05
        for c in d.contact:
            a,b=int(c.geom1),int(c.geom2);dist=float(c.dist)
            if (a in self.robot and b in self.obstacle_ids) or (b in self.robot and a in self.obstacle_ids):
                minimum=min(minimum,dist)
                if dist<=clearance:obstacle=True
            if a in self.robot and b in self.robot and not(a in self.hand_geoms and b in self.hand_geoms):
                if dist<-.0001:selfhit=True
            if (a==self.floor and b in self.robot) or (b==self.floor and a in self.robot):
                if dist<-.0001:selfhit=True
        if exact_clearance:
            minimum=min(minimum,self.obstacle_clearance(d));obstacle|=minimum<=clearance
        return obstacle,selfhit,minimum

    def free(self,q,clearance=.030):
        if np.any(q<self.lower) or np.any(q>self.upper):return False
        self.fk(q);a,b,_=self.contact_metrics(self.plan_data,clearance)
        return not(a or b)

    def ik(self,goal,q):
        q=q.copy();jp=np.zeros((3,self.model.nv));jr=np.zeros_like(jp)
        for _ in range(120):
            p=self.fk(q,False);error=np.asarray(goal)-p
            if np.linalg.norm(error)<.003:return q
            mj.mj_jacSite(self.model,self.plan_data,jp,jr,self.tcp);jac=jp[:,self.vadr]
            dq=jac.T@np.linalg.solve(jac@jac.T+.004*np.eye(3),error)
            q=np.clip(q+np.clip(dq,-.12,.12),self.lower+.01,self.upper-.01)
        return None

    def make_layout(self,seed,obstacles=True):
        # Layout generation must not inherit a previous actor's gripper or dynamics state.
        mj.mj_resetDataKeyframe(self.model,self.data,0)
        rng=np.random.default_rng(seed)
        # Geometric rejection is fixed and independent of every learned policy.
        far=[dict(position=[4+i,4,4],yaw=0.) for i in range(3)]
        self.set_layout(dict(seed=int(seed),obstacles=False,start=self.home.tolist(),goal=[.4,0,.4],goal_q=self.home.tolist(),boxes=far))
        for attempt in range(200):
            start=np.clip(self.home+rng.uniform(-.10,.10,7),self.lower+.05,self.upper-.05)
            candidate=np.clip(self.home+rng.uniform(-1,1,7)*[.7,.6,.65,.7,.65,.45,.5],self.lower+.1,self.upper-.1)
            goal=self.fk(candidate,False);p0=self.fk(start,False)
            if not(.16<goal[0]<.7 and abs(goal[1])<.45 and .18<goal[2]<.75 and .2<np.linalg.norm(goal-p0)<.5):continue
            qgoal=self.ik(goal,start)
            if qgoal is None or not self.free(start) or not self.free(qgoal):continue
            direct=[start+(qgoal-start)*f for f in np.linspace(0,1,21)]
            if not all(self.free(q) for q in direct):continue
            boxes=far
            if obstacles:
                for _ in range(100):
                    f=rng.uniform(.35,.65);middle=self.fk(start+f*(qgoal-start),False)
                    boxes=[dict(position=(middle+rng.uniform(-.012,.012,3)).tolist(),yaw=float(rng.uniform(-np.pi,np.pi)))]
                    for j in range(2):
                        for _ in range(100):
                            pos=rng.uniform([.15,-.38,.20],[.65,.38,.72])
                            if all(np.linalg.norm(pos-np.array(b['position']))>.18 for b in boxes):break
                        boxes.append(dict(position=pos.tolist(),yaw=float(rng.uniform(-np.pi,np.pi))))
                    trial=dict(seed=int(seed),obstacles=True,start=start.tolist(),goal=goal.tolist(),goal_q=qgoal.tolist(),boxes=boxes,generation_attempt=attempt)
                    self.set_layout(trial)
                    if self.free(start) and self.free(qgoal) and not all(self.free(q) for q in direct):break
                else:
                    self.set_layout(dict(seed=int(seed),obstacles=False,start=self.home.tolist(),goal=[.4,0,.4],goal_q=self.home.tolist(),boxes=far));continue
            return dict(seed=int(seed),obstacles=bool(obstacles),start=start.tolist(),goal=goal.tolist(),goal_q=qgoal.tolist(),boxes=boxes,generation_attempt=attempt,direct_path_blocked=bool(obstacles))
        raise RuntimeError(f'No geometrically valid layout for seed {seed}')

    def reset(self,seed=None,obstacles=True,layout=None):
        mj.mj_resetDataKeyframe(self.model,self.data,0)
        if layout is None:layout=self.make_layout(seed,obstacles)
        self.set_layout(layout);self.data.qpos[self.qadr]=layout['start'];self.data.qvel[:]=0
        self.data.ctrl[:7]=layout['start'];self.data.ctrl[7]=0
        for _ in range(200):mj.mj_step(self.model,self.data)
        self.last_ctrl=self.data.ctrl[:7].copy();self.steps=0;self.hold=0
        # Validate a fully refreshed copy: mj_step leaves geometry caches at its
        # pre-integration position. Do not alter the actor's established reset
        # state, camera frame, controller, or any existing evaluation output.
        self.plan_data.qpos[:]=self.data.qpos;self.plan_data.qvel[:]=self.data.qvel
        self.plan_data.ctrl[:]=self.data.ctrl
        self.plan_data.mocap_pos[:]=self.data.mocap_pos;self.plan_data.mocap_quat[:]=self.data.mocap_quat
        mj.mj_forward(self.model,self.plan_data)
        assert not any(self.contact_metrics(self.plan_data,exact_clearance=False)[:2]),('Reset collision',layout['seed'])
        from reset_validation import certify_reset_obstacles
        self.reset_separation_certificates=certify_reset_obstacles(self,self.plan_data)
        return self.observe()

    def observe(self,images=True):
        obs=dict(state=np.r_[self.data.qpos[self.qadr],self.data.qvel[self.vadr],self.goal].astype(np.float32))
        if images:
            assert self.renderer is not None;frames=[]
            for camera in ['front','side']:
                self.renderer.update_scene(self.data,camera=camera);frames.append(self.renderer.render().copy())
            obs['images']=np.stack(frames)
        return obs

    def step(self,command,images=True):
        target=np.clip(np.asarray(command,float),self.lower,self.upper)
        target=self.last_ctrl+np.clip(target-self.last_ctrl,-.06,.06)
        self.data.ctrl[:7]=target;self.data.ctrl[7]=0;self.last_ctrl=target.copy()
        collision=False;self_collision=False;clearance=.05
        for _ in range(25):
            mj.mj_step(self.model,self.data)
            # mj_step integrates q after its collision pass: refresh to that same q.
            mj.mj_kinematics(self.model,self.data);mj.mj_comPos(self.model,self.data);mj.mj_collision(self.model,self.data)
            a,b,c=self.contact_metrics(exact_clearance=False)
            collision|=a;self_collision|=b;clearance=min(clearance,c)
        clearance=min(clearance,self.obstacle_clearance(self.data))
        error=float(np.linalg.norm(self.data.site_xpos[self.tcp]-self.goal))
        quiet=float(np.linalg.norm(self.data.qvel[self.vadr]))<.18
        self.hold=self.hold+1 if error<=.025 and quiet and not(collision or self_collision) else 0
        self.steps+=1
        info=dict(position_error_m=error,obstacle_collision=bool(collision),self_collision=bool(self_collision),minimum_obstacle_clearance_m=float(clearance),success=self.hold>=10,step=self.steps,actual_command=target.tolist(),tcp=self.data.site_xpos[self.tcp].tolist())
        return self.observe(images),info
