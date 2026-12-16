"""Evaluation only: frozen public state policies on identical three-cube PushT layouts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
os.environ.setdefault("VK_ICD_FILENAMES", "/etc/vulkan/icd.d/nvidia_icd.json")

ROOT = Path(__file__).resolve().parent
BASE = Path(os.environ.get("PUSHT_BASE_PROJECT", str(ROOT.parent / "maniskill_pusht_obstacles")))
RAIN = ROOT / "vendor/rain"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(RAIN))

import numpy as np
import torch
from torch import nn


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def frozen_hash(models):
    h = hashlib.sha256()
    for index, model in enumerate(models):
        for key, tensor in sorted(model.state_dict().items()):
            h.update(f"{index}/{key}".encode())
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def freeze(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def init_runtime():
    from common import init_torch, prepare_sapien
    init_torch(20261116)
    physics = prepare_sapien()
    torch.set_num_threads(4)
    # Any accidental training optimizer construction fails instead of updating weights.
    def reject_optimizer(*args, **kwargs):
        raise RuntimeError("Optimizer construction is forbidden in this evaluation-only experiment")
    torch.optim.Optimizer.__init__ = reject_optimizer
    return physics


def register_environment():
    import sapien
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils import sapien_utils
    from mani_skill.utils.registration import register_env
    from obstacle_env import PushTThreeCubesEnv

    @register_env("PushTThreeCubesFrozenState-v1", max_episode_steps=200)
    class FrozenStateEnv(PushTThreeCubesEnv):
        @property
        def _default_human_render_camera_configs(self):
            return [CameraConfig("review", pose=sapien_utils.look_at([.45, .45, .75], [-.1, 0, .02]),
                                 width=192, height=192, fov=1.25)]
    return FrozenStateEnv


def make_environment(count, *, native=False):
    import gymnasium as gym
    return gym.make("PushT-v1" if native else "PushTThreeCubesFrozenState-v1", num_envs=count,
                    obs_mode="state", reward_mode="dense", control_mode="pd_ee_delta_pose",
                    sim_backend="physx_cuda:0", render_backend="gpu:0", enhanced_determinism=True,
                    max_episode_steps=200,
                    sim_config={"gpu_memory_config": {"found_lost_pairs_capacity": 2 ** 22}})


def physics_array(env):
    parts = []
    def visit(value):
        if isinstance(value, dict):
            for key in sorted(value):
                visit(value[key])
        elif isinstance(value, torch.Tensor):
            parts.append(value.detach().reshape(env.num_envs, -1).cpu().numpy())
        else:
            raise TypeError(type(value))
    visit(env.get_state_dict())
    return np.concatenate(parts, axis=1)


class PPOPose(nn.Module):
    def __init__(self):
        super().__init__()
        def mlp(out):
            return nn.Sequential(nn.Linear(31, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                                 nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, out))
        self.actor_logstd = nn.Parameter(torch.zeros(1, 6))
        self.critic = mlp(1)
        self.actor_mean = mlp(6)


class PPOPolicy:
    label = "official_PPO_pose_original"
    description = "Official reward-trained PPO; no demonstration-initialization claim"

    def __init__(self):
        self.model = PPOPose()
        path = ROOT / "models/official_ppo_pose.pt"
        if not path.exists():
            path = ROOT.parent.parent.parent / "2_模型权重/07_obstacle_avoidance/multi_algo_direct_eval/models/official_ppo_pose.pt"
        values = torch.load(path, map_location="cpu", weights_only=True)
        assert tuple(values["actor_mean.0.weight"].shape) == (256, 31)
        assert tuple(values["actor_mean.6.weight"].shape) == (6, 256)
        self.model.load_state_dict(values, strict=True)
        freeze(self.model).cuda()
        self.models = [self.model]
        self.identities = {"checkpoint": str(path), "sha256": digest(path),
                           "input_dim": 31, "action_dim": 6, "demonstration_initialization": "not_present"}

    def reset(self, count, max_steps):
        pass

    def action(self, observation, step):
        return self.model.actor_mean(observation), torch.zeros(len(observation), dtype=torch.int64, device="cuda")


class RainPolicy:
    def __init__(self, refined):
        from scripts.load_refiner import load_fixed_flow
        from scripts.evaluate_rain import load_learned_heads
        from src.policies.maniskill_uact_fresh_flow import load_frozen_uact
        from src.policies.maniskill_uact_fm_learned_route import PreOnlyRouterInferenceCore
        from src.runtime.maniskill_fair_inference import UACTInferenceCore, UACTMeanInferenceCore, FixedStepRefiner
        self.refined = refined
        self.label = "RAIN_original" if refined else "ACT_UACT_proposal_C0"
        self.description = "Released RAIN" if refined else "RAIN's released U-ACT proposal, no refinement; ACT-derived baseline"
        folder = ROOT / "models/pusht"
        wfolder = folder if (folder / "uact.pt").exists() else (ROOT.parent.parent.parent / "2_模型权重/07_obstacle_avoidance/multi_algo_direct_eval/models/pusht")
        self.identities = {
            "uact.pt": digest(wfolder / "uact.pt"),
            "flow.pt": digest(wfolder / "flow.pt"),
            "heads.pt": digest(wfolder / "heads.pt"),
            "route.json": digest(folder / "route.json"),
        }
        self.uact, self.provenance = load_frozen_uact(wfolder / "uact.pt", device="cuda")
        self.flow, flow_state = load_fixed_flow(wfolder / "flow.pt", torch.device("cuda"))
        assert self.provenance["sha256"] == flow_state["uact_source"]["sha256"]
        assert self.flow.config.obs_dim == 31 and self.flow.config.act_dim == 6
        self.heads = load_learned_heads(torch.load(wfolder / "heads.pt", map_location="cpu", weights_only=False), torch.device("cuda"))
        self.route = json.loads((folder / "route.json").read_text())
        assert self.route["flow_checkpoint"]["sha256"] == self.identities["flow.pt"]
        assert self.route["router_checkpoint"]["sha256"] == self.identities["heads.pt"]
        self.decision = freeze(UACTInferenceCore(self.uact))
        self.mean_only = freeze(UACTMeanInferenceCore(self.uact))
        head = self.heads
        self.router = freeze(PreOnlyRouterInferenceCore(
            head["uact_head"], feature_mean=head["uact_head_feature_mean"],
            feature_scale=head["uact_head_feature_scale"], target_location=head["target_location"],
            target_scale=head["target_scale"], costs=torch.as_tensor(self.route["costs"], device="cuda"),
            beta=float(self.route["beta"]), compute_price=float(self.route["compute_price"])))
        self.refiners = {c: freeze(FixedStepRefiner(self.flow, c)) for c in (1, 2, 3)}
        self.transition_bias = torch.zeros(4, 4, device="cuda")
        if "transition_probability" in self.route:
            matrix = torch.as_tensor(self.route["transition_probability"], device="cuda", dtype=torch.float32)
            self.transition_bias = -torch.log(torch.linalg.matrix_power(matrix, 8).clamp_min(1e-9)) * float(self.route["transition_strength"])
        self.models = [self.uact, self.flow, self.router]
        self.identities["model_config"] = self.provenance["model_config"]

    def reset(self, count, max_steps):
        from src.policies.maniskill_uact_current_action_flow import temporal_aggregation_weight_table
        self.horizon = self.uact.config.num_queries
        self.storage = torch.zeros(count, max_steps, max_steps + self.horizon, 6, device="cuda")
        self.weights = temporal_aggregation_weight_table(self.horizon, .01, device=torch.device("cuda"))
        self.histories = None
        self.deferred = []
        self.previous_c = None
        self.cached = None

    def action(self, observation, step):
        from src.policies.maniskill_uact_current_action_flow import aggregate_uact_chunk
        from src.runtime.maniskill_fair_inference import backfill_temporal_aggregation_proposals
        from src.policies.maniskill_uact_mars_action_flow import fill_causal_source_chunk
        if self.histories is None:
            self.histories = observation[:, None].repeat(1, 2, 1)
        else:
            self.histories = torch.stack([self.histories[:, -1], observation], dim=1)
        count = len(observation)
        if step % 8:
            self.deferred.append(self.histories.clone())
        else:
            if self.deferred:
                assert len(self.deferred) == 7
                delayed = torch.stack(self.deferred, dim=1).reshape(count * 7, 2, 31)
                means = self.mean_only(delayed).reshape(count, 7, self.horizon, 6)
                for i in range(count):
                    backfill_temporal_aggregation_proposals(self.storage[i], means[i],
                        first_timestep=step - 7, proposal_horizon=self.horizon)
                self.deferred.clear()
            mean, uncertainty = self.decision(self.histories)
            base = torch.stack([aggregate_uact_chunk(self.storage[i], mean[i], timestep=step,
                                aggregation_k=.01, weight_table=self.weights) for i in range(count)]).clamp(-1, 1)
            source = torch.empty(count, self.flow.config.chunk_horizon, 6, device="cuda")
            fill_causal_source_chunk(source, base, mean)
            if self.refined:
                bias = torch.zeros(count, 4, device="cuda") if self.previous_c is None else self.transition_bias[self.previous_c]
                choice, _, _ = self.router(self.histories, source, uncertainty, bias)
            else:
                choice = torch.zeros(count, dtype=torch.int64, device="cuda")
            self.cached = source[:, :8].clone()
            for c in (1, 2, 3):
                selected = choice == c
                if selected.any():
                    self.cached[selected] = self.refiners[c](self.histories[selected], source[selected])
            self.previous_c = choice
        return self.cached[:, step % 8], self.previous_c


def wilson(successes, count):
    z = 1.959963984540054
    p = successes / count
    den = 1 + z * z / count
    middle = (p + z * z / (2 * count)) / den
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / den
    return [middle - radius, middle + radius]


def write_video(path, frames):
    import imageio.v2 as imageio
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=20, codec="libx264", macro_block_size=1,
                            ffmpeg_params=["-crf", "25"]) as writer:
        for frame in frames:
            writer.append_data(frame)


@torch.inference_mode()
def rollout_batch(policy, seeds, max_steps, batch_index, output, *, smoke=False):
    env = make_environment(len(seeds))
    u = env.unwrapped
    try:
        torch.manual_seed(20261116 + batch_index)
        obs, initial_info = u.reset(seed=seeds, options={"reconfigure": True})
        assert obs.shape == (len(seeds), 43), obs.shape
        assert u.action_space.shape[-1] == 6, u.action_space
        assert len(u.cubes) == 3 and float(u.cube_half_size) == .02
        assert float(u.curriculum) == 1.0
        initial_state = obs.cpu().numpy().copy()
        initial_physics = physics_array(u)
        initial_cubes = np.stack([cube.pose.raw_pose.cpu().numpy().copy() for cube in u.cubes], axis=1)
        # Complete initial states must match across algorithms, including cube placement.
        initial_hashes = [hashlib.sha256(initial_physics[i].tobytes() + initial_state[i].tobytes()).hexdigest()
                          for i in range(len(seeds))]
        policy.reset(len(seeds), max_steps)
        active = ~initial_info["success"].clone()
        successes = initial_info["success"].clone()
        collision = torch.zeros_like(active)
        robot_hit = collision.clone()
        tee_hit = collision.clone()
        max_coverage = u.pseudo_render_intersection().clone()
        final_coverage = max_coverage.clone()
        lengths = np.zeros(len(seeds), dtype=np.int64)
        peak = torch.zeros(len(seeds), device="cuda")
        arrays = {k: [] for k in ["state_pre", "state_post", "action", "coverage", "selected_c", "joint_target"]}
        frames = [u.render_rgb_array("review").cpu().numpy().copy()]
        latencies = []
        begin = time.monotonic()
        for step in range(max_steps):
            if not active.any():
                break
            torch.cuda.synchronize()
            tick = time.perf_counter()
            action, c = policy.action(obs[:, :31], step)
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - tick) * 1000)
            action = action.clamp(-1, 1).clone()
            action[~active] = 0
            assert torch.isfinite(action).all() and action.shape == (len(seeds), 6)
            arrays["state_pre"].append(obs.cpu().numpy().copy())
            arrays["action"].append(action.cpu().numpy().copy())
            arrays["selected_c"].append(c.cpu().numpy().copy())
            obs, _, _, _, info = u.step(action)
            arrays["state_post"].append(obs.cpu().numpy().copy())
            arrays["coverage"].append(info["coverage"].cpu().numpy().copy())
            arrays["joint_target"].append(u.agent.controller.controllers["arm"]._target_qpos.cpu().numpy().copy())
            frames.append(u.render_rgb_array("review").cpu().numpy().copy())
            max_coverage = torch.maximum(max_coverage, torch.where(active, info["coverage"], max_coverage))
            done = active & (info["success"] | info["collision"] | (step == max_steps - 1))
            lengths[done.cpu().numpy()] = step + 1
            successes[done] = info["success"][done]
            collision[done] = info["collision"][done]
            robot_hit[done] = info["robot_collision"][done]
            tee_hit[done] = info["tee_collision"][done]
            final_coverage[done] = info["coverage"][done]
            peak[done] = u.peak_contact_impulse[done]
            active &= ~done
        arrays = {key: np.asarray(value) for key, value in arrays.items()}
        frames = np.asarray(frames)
        rows = []
        for i, seed in enumerate(seeds):
            n = int(lengths[i])
            case = {key: value[:n, i].copy() for key, value in arrays.items()}
            case.update(initial_state=initial_state[i], initial_physics=initial_physics[i],
                        initial_cubes=initial_cubes[i])
            assert all(np.isfinite(value).all() for value in case.values())
            if n > 1:
                assert np.array_equal(case["state_pre"][1:], case["state_post"][:-1])
            row = dict(policy=policy.label, seed=seed, success=int(successes[i]), collision=int(collision[i]),
                       robot_collision=int(robot_hit[i]), tee_collision=int(tee_hit[i]), steps=n,
                       maximum_coverage=float(max_coverage[i]), final_coverage=float(final_coverage[i]),
                       peak_obstacle_impulse_Ns=float(peak[i]), timeout=int(not successes[i] and not collision[i]),
                       initial_state_sha256=initial_hashes[i], optimizer_updates=0)
            folder = output / policy.label
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / f"seed_{seed}.npz", **case)
            save(folder / f"seed_{seed}.json", row)
            if smoke or seed < 261116003:
                video = output / "videos" / policy.label / f"seed_{seed}.mp4"
                write_video(video, frames[:n + 1, i])
                row["video"] = str(video.relative_to(ROOT))
                if smoke:
                    import imageio.v2 as imageio
                    imageio.imwrite(str(output / f"{policy.label}_initial.png"), frames[0, i])
            rows.append(row)
        return rows, dict(wall_seconds=time.monotonic() - begin, inference_batch_mean_ms=float(np.mean(latencies)),
                          inference_batch_p95_ms=float(np.percentile(latencies, 95)), episodes=len(seeds),
                          max_memory_allocated_bytes=int(torch.cuda.max_memory_allocated()))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=10)
    args = parser.parse_args()
    runtime = init_runtime()
    register_environment()
    output = ROOT / ("preflight" if args.smoke else "results")
    output.mkdir(parents=True, exist_ok=True)
    max_steps = 40 if args.smoke else 200
    seeds = list(range(961116000, 961116002)) if args.smoke else list(range(261116000, 261116000 + args.episodes))
    policies = [PPOPolicy(), RainPolicy(False), RainPolicy(True)]
    source_names = [ROOT / "evaluate_frozen.py", BASE / "obstacle_env.py", BASE / "common.py"]
    source_names += sorted((RAIN / "src").rglob("*.py")) + sorted((RAIN / "scripts").glob("*.py"))
    source_hashes = {str(p): digest(p) for p in source_names}
    protocol = dict(version=1, task="Three physical 4cm cubes randomized at reset; frozen pretrained policies",
                    policy_labels=[p.label for p in policies], episodes_per_policy=len(seeds), seeds=seeds,
                    batch_size=args.batch_size, max_controls=max_steps, physical_gpu=2,
                    control_mode="pd_ee_delta_pose", policy_observation="Original 31D state only; cube coordinates are diagnostics only",
                    full_diagnostic_state_dimension=43, obstacle_count=3, cube_edge_m=.04,
                    success="Coverage >= native PushT threshold (0.90) before timeout, with no earlier robot-link/T to cube contact",
                    collision_impulse_threshold_Ns=1e-6, optimizer_updates=0, runtime=runtime,
                    weights={p.label: p.identities for p in policies}, source_sha256=source_hashes,
                    limitations=["ACT entry is the released RAIN U-ACT proposal, not a vanilla ACT checkpoint",
                                 "PPO entry is standard official reward-trained PPO, not PPO plus demonstration initialization",
                                 "Training demonstrations and training budgets are not matched across public model families",
                                 "Original state policies do not receive newly added cube coordinates",
                                 "No eligible original DP, RNR-DP, or A2A PushT state checkpoint has been identified"],
                    smoke=args.smoke)
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        raise RuntimeError(f"Preserve existing evaluation; output already registered: {protocol_path}")
    save(protocol_path, protocol)
    if not args.smoke:
        smoke = json.loads((ROOT / "preflight/summary.json").read_text())
        assert smoke["status"] == "complete" and smoke["optimizer_updates"] == 0
    all_rows = []
    reference_initial = {}
    fingerprints = {}
    summaries = {}
    for policy in policies:
        before_hash = frozen_hash(policy.models)
        fingerprints[policy.label] = {"before": before_hash}
        policy_rows = []
        batch_stats = []
        for batch_index, start in enumerate(range(0, len(seeds), args.batch_size)):
            rows, stats = rollout_batch(policy, seeds[start:start + args.batch_size], max_steps,
                                        batch_index, output, smoke=args.smoke)
            for row in rows:
                seed = row["seed"]
                if seed in reference_initial:
                    assert reference_initial[seed] == row["initial_state_sha256"], (policy.label, seed)
                else:
                    reference_initial[seed] = row["initial_state_sha256"]
            policy_rows.extend(rows)
            all_rows.extend(rows)
            batch_stats.append(stats)
            save(output / "status.json", dict(status="running", policy=policy.label,
                 policy_episodes_completed=len(policy_rows), total_episodes_completed=len(all_rows), optimizer_updates=0))
            print(json.dumps({"policy": policy.label, "completed": len(policy_rows),
                              "successes": sum(x["success"] for x in policy_rows),
                              "collisions": sum(x["collision"] for x in policy_rows)}, ensure_ascii=False), flush=True)
        after_hash = frozen_hash(policy.models)
        assert before_hash == after_hash, "Frozen policy changed during evaluation"
        assert all(p.grad is None and not p.requires_grad for model in policy.models for p in model.parameters())
        fingerprints[policy.label]["after"] = after_hash
        n = len(policy_rows)
        successes = sum(x["success"] for x in policy_rows)
        hits = sum(x["collision"] for x in policy_rows)
        summaries[policy.label] = dict(description=policy.description, episodes=n, successes=successes,
            success_rate=successes/n, success_wilson95=wilson(successes,n), collision_rate=hits/n,
            collision_wilson95=wilson(hits,n), timeout_rate=sum(x["timeout"] for x in policy_rows)/n,
            mean_maximum_coverage=float(np.mean([x["maximum_coverage"] for x in policy_rows])),
            mean_final_coverage=float(np.mean([x["final_coverage"] for x in policy_rows])), batch_statistics=batch_stats)
        save(output / f"{policy.label}/summary.json", summaries[policy.label])
    fields = sorted(set().union(*(row.keys() for row in all_rows)))
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    payload = dict(status="complete", optimizer_updates=0, protocol_sha256=digest(protocol_path),
                   paired_initial_states_bitwise_equal=True, fingerprints=fingerprints, policies=summaries,
                   requested_algorithms_not_tested={
                       "original_DP": "No eligible three-dimensional state PushT checkpoint available",
                       "RNR-DP": "Official source/data available; no public trained PushT checkpoint identified",
                       "A2A": "Official RoboVerse source available; no public trained ManiSkill PushT checkpoint identified",
                       "PPO_demonstration_initialization": "No such checkpoint supplied; official PPO is reported separately"})
    save(output / "summary.json", payload)
    save(output / "status.json", dict(status="complete", total_episodes=len(all_rows), optimizer_updates=0))
    print(json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
