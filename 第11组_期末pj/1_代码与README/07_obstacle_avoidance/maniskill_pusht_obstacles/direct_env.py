"""Same three-cube physics, explicit RGB front and TCP-mounted wrist cameras."""
import numpy as np
import sapien
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from obstacle_env import PushTThreeCubesEnv


@register_env('PushTThreeCubesDirect-v1',max_episode_steps=150)
class DirectEnv(PushTThreeCubesEnv):
    @property
    def _default_human_render_camera_configs(self):
        return [CameraConfig('front',pose=sapien_utils.look_at([.40,0,.65],[-.12,0,.02]),width=240,height=240,fov=1.2),
            CameraConfig('wrist',pose=sapien.Pose(),mount=self.agent.tcp,width=240,height=240,fov=1.3),
            CameraConfig('review',pose=sapien_utils.look_at([.45,.45,.75],[-.1,0,.02]),width=256,height=256,fov=1.25)]

    def reset(self,*args,**kwargs):
        result=super().reset(*args,**kwargs)
        # Simulation camera calibration only: fixed above-TCP offset at reset,
        # then truly rigid to the wrist for the episode. No T/goal truth used.
        if hasattr(self,'_human_render_cameras') and 'wrist' in self._human_render_cameras:
            p=self.agent.tcp.pose.p.detach().cpu().numpy();q=self.agent.tcp.pose.q.detach().cpu().numpy()
            camera=self._human_render_cameras['wrist'].camera
            for i,(xyz,quat) in enumerate(zip(p,q)):
                tcp=sapien.Pose(xyz,quat)
                eye=xyz+np.array([.16,0,.12]);target=xyz+np.array([0,-.10,-.025])
                desired=sapien_utils.look_at(eye,target)
                # look_at may return ManiSkill Pose or sapien.Pose depending version.
                if hasattr(desired,'sp'):desired=desired.sp
                camera._render_cameras[i].set_local_pose(tcp.inv()*desired)
            camera._cached_local_pose=None
        return result


def make_direct_env(count):
    import gymnasium as gym
    return gym.make('PushTThreeCubesDirect-v1',num_envs=count,obs_mode='state',reward_mode='dense',control_mode='pd_ee_delta_pos',
        sim_backend='physx_cuda:0',render_backend='gpu:0',enhanced_determinism=True,
        sim_config=dict(gpu_memory_config=dict(found_lost_pairs_capacity=2**22)))
