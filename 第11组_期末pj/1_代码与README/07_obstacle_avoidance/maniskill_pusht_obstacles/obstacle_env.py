"""Official PushT with three randomized fixed cubes and substep contact monitoring."""
import numpy as np
import torch
import sapien
from mani_skill.envs.tasks.tabletop.push_t import PushTEnv
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs import Pose


def rectangle_separated(ca, angle_a, half_a, cb, angle_b, half_b, margin=0.015):
    """Batched 2-D SAT separation; conservative clearance for cube placement."""
    def axes(a):
        return torch.stack([torch.stack([a.cos(), a.sin()], -1), torch.stack([-a.sin(), a.cos()], -1)], 1)
    aa, ab = axes(angle_a), axes(angle_b)
    directions = torch.cat([aa, ab], 1)
    distance = torch.abs(torch.einsum("bkd,bd->bk", directions, cb-ca))
    radius_a = (torch.abs(torch.einsum("bkd,bjd->bkj", directions, aa)) * half_a).sum(-1)
    radius_b = (torch.abs(torch.einsum("bkd,bjd->bkj", directions, ab)) * half_b).sum(-1)
    return (distance > radius_a+radius_b+margin).any(-1)


def separated_from_tee(cube, yaw, tee_pos, tee_quat):
    q = tee_quat
    angle = torch.atan2(2*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]), 1-2*(q[:, 2]**2+q[:, 3]**2))
    valid = torch.ones(len(cube), dtype=torch.bool, device=cube.device)
    for local_y, half in [(-0.0375, [0.1, 0.025]), (0.0625, [0.025, 0.075])]:
        center = tee_pos[:, :2]+torch.stack([-angle.sin()*local_y, angle.cos()*local_y], -1)
        valid &= rectangle_separated(cube, yaw, torch.tensor([0.02, 0.02], device=cube.device), center, angle, torch.tensor(half, device=cube.device))
    return valid


@register_env("PushTThreeCubes-v1", max_episode_steps=150)
class PushTThreeCubesEnv(PushTEnv):
    cube_half_size = 0.02
    contact_impulse_threshold = 1e-6

    def __init__(self, *args, **kwargs):
        self.curriculum = 1.0
        self._contact_query = None
        super().__init__(*args, **kwargs)

    def _load_scene(self, options):
        super()._load_scene(options)
        self.cubes = []
        for i, color in enumerate([[0.1, 0.25, 0.9, 1], [0.9, 0.6, 0.05, 1], [0.1, 0.7, 0.3, 1]]):
            b = self.scene.create_actor_builder()
            b.add_box_collision(half_size=[self.cube_half_size]*3)
            b.add_box_visual(half_size=[self.cube_half_size]*3, material=sapien.render.RenderMaterial(base_color=color))
            b.initial_pose = sapien.Pose(p=[1.5+i*0.1, 1.5, 0.02])
            self.cubes.append(b.build_kinematic(name=f"obstacle_cube_{i}"))
        self.collision_seen = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.robot_collision_seen = self.collision_seen.clone()
        self.tee_collision_seen = self.collision_seen.clone()
        self.peak_contact_impulse = torch.zeros(self.num_envs, device=self.device)
        self.obstacle_features = torch.zeros(self.num_envs, 12, device=self.device)
        self._contact_query = None

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        # The parent reset writes qpos, but BaseEnv normally refreshes forward
        # kinematics only after this hook. Placement must use the new TCP pose,
        # never the previous episode's cached link pose.
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all()
            self.scene.px.gpu_update_articulation_kinematics()
            self.scene._gpu_fetch_all()
        count = len(env_idx)
        self.collision_seen[env_idx] = False
        self.robot_collision_seen[env_idx] = False
        self.tee_collision_seen[env_idx] = False
        self.peak_contact_impulse[env_idx] = 0
        positions = []
        for i, cube in enumerate(self.cubes):
            chosen = torch.zeros(count, 2, device=self.device)
            chosen_yaw = torch.zeros(count, device=self.device)
            accepted = torch.zeros(count, dtype=torch.bool, device=self.device)
            for _ in range(128):
                xy = torch.rand(count, 2, device=self.device)*torch.tensor([0.66, 0.72], device=self.device)+torch.tensor([-0.40, -0.34], device=self.device)
                yaw = torch.rand(count, device=self.device)*2*torch.pi
                valid = separated_from_tee(xy, yaw, self.tee.pose.p[env_idx], self.tee.pose.q[env_idx])
                valid &= separated_from_tee(xy, yaw, self.goal_tee.pose.p[env_idx], self.goal_tee.pose.q[env_idx])
                valid &= torch.linalg.vector_norm(xy-self.agent.tcp.pose.p[env_idx, :2], dim=-1) > 0.07
                for previous in positions:
                    valid &= torch.linalg.vector_norm(xy-previous, dim=-1) > 0.085
                if self.curriculum < 1:
                    # Always three physical cubes. Early training moves them away from the central manipulation region.
                    far = torch.linalg.vector_norm(xy-torch.tensor([-0.10, 0.02], device=self.device), dim=-1) > 0.27
                    valid &= far | (torch.rand(count, device=self.device) < self.curriculum)
                take = valid & ~accepted
                chosen[take], chosen_yaw[take] = xy[take], yaw[take]
                accepted |= valid
                if accepted.all():
                    break
            assert accepted.all(), "Cube placement rejection budget exhausted; retain failure, do not change layout criteria"
            positions.append(chosen)
            p = torch.cat([chosen, torch.full((count, 1), 0.02, device=self.device)], -1)
            q = torch.zeros(count, 4, device=self.device)
            q[:, 0], q[:, 3] = (chosen_yaw/2).cos(), (chosen_yaw/2).sin()
            cube.set_pose(Pose.create_from_pq(p=p, q=q))
            self.obstacle_features[env_idx, i*4:i*4+3] = p
            self.obstacle_features[env_idx, i*4+3] = chosen_yaw

    def _get_obs_extra(self, info):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            obs["obstacles_xyz_yaw"] = self.obstacle_features
        return obs

    def _before_control_step(self):
        super()._before_control_step()
        if self._contact_query is None:
            links = list(self.agent.robot.get_links())
            self._contact_pair_tee = []
            pairs = []
            for cube in self.cubes:
                for body, is_tee in [(link, False) for link in links]+[(self.tee, True)]:
                    pairs.extend(zip(body._bodies, cube._bodies))
                    self._contact_pair_tee.append(is_tee)
            self._contact_query = self.scene.px.gpu_create_contact_pair_impulse_query(pairs)
            self._tee_pair_mask = torch.tensor(self._contact_pair_tee, device=self.device, dtype=torch.bool)

    def _after_simulation_step(self):
        super()._after_simulation_step()
        if self._contact_query is None:
            return
        self.scene.px.gpu_query_contact_pair_impulses(self._contact_query)
        impulses = self._contact_query.cuda_impulses.torch().reshape(-1, self.num_envs, 3)
        magnitudes = torch.linalg.vector_norm(impulses, dim=-1)
        robot = magnitudes[~self._tee_pair_mask].amax(0)
        tee = magnitudes[self._tee_pair_mask].amax(0)
        peak = torch.maximum(robot, tee)
        self.peak_contact_impulse = torch.maximum(self.peak_contact_impulse, peak)
        self.robot_collision_seen |= robot > self.contact_impulse_threshold
        self.tee_collision_seen |= tee > self.contact_impulse_threshold
        self.collision_seen |= self.robot_collision_seen | self.tee_collision_seen

    def evaluate(self):
        info = super().evaluate()
        info["task_success"] = info["success"].clone()
        info["collision"] = self.collision_seen.clone()
        info["robot_collision"] = self.robot_collision_seen.clone()
        info["tee_collision"] = self.tee_collision_seen.clone()
        info["success"] &= ~self.collision_seen
        info["fail"] = self.collision_seen.clone()
        info["coverage"] = self.pseudo_render_intersection()
        return info

    def compute_dense_reward(self, obs, action, info):
        reward = super().compute_dense_reward(obs, action, info)
        return reward - 5.0*info["collision"].float()
