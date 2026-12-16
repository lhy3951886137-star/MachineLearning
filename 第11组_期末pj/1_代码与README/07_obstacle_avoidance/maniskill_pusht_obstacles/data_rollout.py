"""Same-run state/action/image recording for registered collection and evaluation."""
from pathlib import Path
import json
import time
import numpy as np
import torch
from common import ROOT, read, save, sha
from official_ppo import Agent, load_official
from state_act import StateACT


def load_teacher():
    complete = read('runs/ppo/train_complete.json')
    path = ROOT/'runs/ppo/best.pt'
    assert sha(path) == complete['checkpoint_sha256']
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = Agent(43)
    model.load_state_dict(checkpoint['agent'], strict=True)
    return model.cuda().eval(), complete['checkpoint_sha256']


def load_student(label):
    complete = read(f'runs/{label}/train_complete.json')
    path = ROOT/f'runs/{label}/best.pt'
    assert sha(path) == complete['checkpoint_sha256']
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = StateACT(checkpoint['statistics'])
    model.load_state_dict(checkpoint['actor'], strict=True)
    return model.cuda().eval(), complete['checkpoint_sha256']


def physical_array(u):
    columns = []
    def visit(value):
        if isinstance(value, dict):
            for key in sorted(value):
                visit(value[key])
        elif isinstance(value, torch.Tensor):
            assert value.shape[0] == u.num_envs
            columns.append(value.detach().reshape(u.num_envs, -1).cpu().numpy())
        else:
            raise TypeError(type(value))
    visit(u.get_state_dict())
    return np.concatenate(columns, axis=1)


class Policy:
    def __init__(self, model, kind):
        self.model, self.kind = model, kind
        self.calls, self.latencies = 0, []
        self.commands = None

    @torch.no_grad()
    def action(self, observation, time_step):
        if self.kind == 'ppo' or time_step % 5 == 0:
            torch.cuda.synchronize()
            start = time.perf_counter()
            self.commands = self.model.action(observation) if self.kind == 'ppo' else self.model.predict(observation)
            torch.cuda.synchronize()
            self.latencies.append((time.perf_counter()-start)*1000)
            self.calls += 1
            assert torch.isfinite(self.commands).all()
        action = self.commands if self.kind == 'ppo' else self.commands[:, time_step % 5]
        return action.clamp(-1, 1)


def rollout(model, kind, env, seeds, record_images=False, prefix_actions=None, prefix_length=0):
    """One real continuous episode per slot; inactive rows are excluded from every saved trace."""
    u = env.unwrapped
    # Fresh scene removes preceding rollouts' PhysX contact warm-start state.
    obs, reset_info = u.reset(seed=seeds, options=dict(reconfigure=True))
    initial_physics, initial_observations = physical_array(u), obs.detach().cpu().numpy().copy()
    if prefix_actions is not None:
        for t in range(prefix_length):
            obs, _, _, _, _ = u.step(torch.as_tensor(prefix_actions[t], device='cuda', dtype=torch.float32))
    prefix_observations = obs.detach().cpu().numpy().copy()
    prefix_physics = physical_array(u)
    policy = Policy(model, kind)
    count = len(seeds)
    active = torch.ones(count, dtype=torch.bool, device='cuda')
    success, collision, robot_collision, tee_collision = [torch.zeros_like(active) for _ in range(4)]
    terminal_coverage = torch.zeros(count, device='cuda')
    maximum_coverage = u.pseudo_render_intersection().clone()
    prefix_coverages = maximum_coverage.detach().cpu().numpy().copy()
    peak = torch.zeros(count, device='cuda')
    lengths = np.zeros(count, dtype=np.int64)
    pre_states, post_states, actions, coverage, joint_targets = [], [], [], [], []
    pre_physics, post_physics = [], []
    pre_frames, post_frames = [], []
    frame = u.render_rgb_array().detach().cpu().numpy().copy() if record_images else None
    started = time.time()
    for t in range(150):
        action = policy.action(obs, t)
        action[~active] = 0
        pre_states.append(obs.detach().cpu().numpy().copy())
        pre_physics.append(physical_array(u))
        actions.append(action.detach().cpu().numpy().copy())
        next_obs, _, _, _, info = u.step(action)
        post_states.append(next_obs.detach().cpu().numpy().copy())
        post_physics.append(physical_array(u))
        joint_targets.append(u.agent.controller.controllers['arm']._target_qpos.detach().cpu().numpy().copy())
        coverage.append(info['coverage'].detach().cpu().numpy().copy())
        if record_images:
            post_frame = u.render_rgb_array().detach().cpu().numpy().copy()
            pre_frames.append(frame)
            post_frames.append(post_frame)
            frame = post_frame
        maximum_coverage = torch.maximum(maximum_coverage, torch.where(active, info['coverage'], torch.zeros_like(maximum_coverage)))
        done = active & (info['success'] | info['collision'] | torch.full_like(active, t == 149))
        lengths[done.cpu().numpy()] = t+1
        for dst, key in [(success,'success'),(collision,'collision'),(robot_collision,'robot_collision'),(tee_collision,'tee_collision')]:
            dst[done] = info[key][done]
        terminal_coverage[done] = info['coverage'][done]
        peak[done] = u.peak_contact_impulse[done]
        active &= ~done
        obs = next_obs
        assert torch.isfinite(obs).all()
        if not active.any():
            break
    arrays = {name:np.asarray(value) for name,value in [('state_pre',pre_states),('state_post',post_states),('physics_pre',pre_physics),('physics_post',post_physics),('action',actions),('coverage',coverage),('joint_target',joint_targets)]}
    if record_images:
        arrays.update(images_pre=np.asarray(pre_frames), images_post=np.asarray(post_frames))
    cases = []
    for i, seed in enumerate(seeds):
        length = int(lengths[i])
        assert length > 0
        data = {name:value[:length,i].copy() for name,value in arrays.items()}
        assert np.array_equal(data['state_pre'][1:],data['state_post'][:-1])
        assert np.array_equal(data['physics_pre'][1:],data['physics_post'][:-1])
        assert all(np.isfinite(a).all() for a in data.values())
        if record_images:
            assert np.array_equal(data['images_pre'][1:],data['images_post'][:-1])
        metric = dict(seed=int(seed), success=int(success[i]), collision=int(collision[i]), robot_collision=int(robot_collision[i]), tee_collision=int(tee_collision[i]),
                      maximum_coverage=float(maximum_coverage[i]), terminal_coverage=float(terminal_coverage[i]), steps=length,
                      peak_obstacle_contact_impulse_Ns=float(peak[i]), timeout=int(not success[i] and not collision[i]),
                      action_TV_normalized=float(np.linalg.norm(np.diff(data['action'],axis=0),axis=-1).sum()))
        meta = dict(summary=metric, reset_seed_list=seeds, slot=i, initial_physics=initial_physics[i].tolist(), initial_observation=initial_observations[i].tolist(),
                    prefix_observation=prefix_observations[i].tolist(), prefix_physics=prefix_physics[i].tolist(), prefix_length=prefix_length, policy_kind=kind,
                    prefix_coverage=float(prefix_coverages[i]),
                    observations='43D simulation state, including original31D and3 cube xyz/yaw; explicit privileged-state experiment',
                    inference_batch_size=count, batch_inference_latencies_ms=policy.latencies, batch_wall_seconds=time.time()-started)
        cases.append((meta,data))
    return cases


def write_case(folder, stem, meta, data):
    folder = ROOT/folder
    folder.mkdir(parents=True, exist_ok=True)
    jp, ap = folder/(stem+'.json'), folder/(stem+'.npz')
    assert not jp.exists() and not ap.exists(), 'Preserve committed and uncommitted outputs; no implicit overwrite'
    temp = ap.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **data)
    temp.replace(ap)
    save(jp.relative_to(ROOT), meta)
    return dict(metadata=str(jp.relative_to(ROOT)), arrays=str(ap.relative_to(ROOT)), sha256=sha(ap), metadata_sha256=sha(jp),
                length=len(data['action']), seed=meta['summary']['seed'], success=meta['summary']['success'])
