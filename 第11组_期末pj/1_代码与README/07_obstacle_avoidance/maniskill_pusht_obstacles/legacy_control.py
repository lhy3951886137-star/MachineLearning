"""Restore the exact official demo-commit translation-only delta IK semantics."""
import ast
import torch
from common import ROOT, sha, save, now


def enable():
    from mani_skill.agents.controllers.pd_ee_pose import PDEEPosController
    if getattr(PDEEPosController.set_action, '_original_demo_compat', False):
        return
    original_file = ROOT/'vendor/original_demo_source/mani_skill/agents/controllers/utils/kinematics.py'
    assert original_file.exists()
    tree = ast.parse(original_file.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Kinematics')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'compute_ik')
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    ns = dict(torch=torch)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(original_file), 'exec'), ns)
    original_ik = ns['compute_ik']
    audit_done = False

    def set_action(self, action):
        nonlocal audit_done
        assert self.config.use_delta and not self.config.use_target and self.config.frame == 'root_translation'
        assert action.shape[-1] == 3, 'This compatibility adapter is only for official pd_ee_delta_pos'
        action = self._preprocess_action(action)
        self._step = 0
        self._start_qpos = self.qpos
        self._target_pose = self.compute_target_pose(self.ee_pose_at_base, action)
        full_qpos = self.articulation.get_qpos()
        q0 = full_qpos[:, self.kinematics.active_ancestor_joint_idxs]
        jacobian = self.kinematics.pk_chain.jacobian(q0)[:, :3]
        self._target_qpos = q0 + (torch.linalg.pinv(jacobian) @ action.unsqueeze(-1)).squeeze(-1)
        if not audit_done:
            # Golden calculation is executed from the immutable upstream demo-commit function body.
            self.kinematics.use_gpu_ik = True
            expected = original_ik(self.kinematics, self._target_pose, full_qpos, pos_only=True, action=action, use_delta_ik_solver=True)
            error = float((expected-self._target_qpos).abs().max())
            assert error <= 1e-7
            save('preflight/original_controller/golden_ik_audit.json', dict(status='PASS', upstream_commit='baab60ede2e89167c1b7aaed41a9aa8e690a9d1e', upstream_kinematics_sha256=sha(original_file), original_delta_IK_max_error_rad=error, optimizer_updates=0, checked_beijing=now(), changed='Restore translation-only3D pseudoinverse; current default6D damped IK is incompatible with this published policy'))
            audit_done = True
        if self.config.interpolate:
            self._step_size = (self._target_qpos-self._start_qpos)/self._sim_steps
        else:
            self.set_drive_targets(self._target_qpos)

    set_action._original_demo_compat = True
    PDEEPosController.set_action = set_action
