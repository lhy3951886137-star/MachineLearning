"""Compare the batched adapter with the author's unmodified single-episode RAIN rollout."""
from types import SimpleNamespace
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn
import evaluate_frozen as target


class FixedObservationReplay:
    def __init__(self, states):
        self.states = states
        self.actions = []
        self.index = 0

    def reset(self, seed):
        self.index = 0
        self.actions = []
        return self.states[0], {"success": False}

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        self.index += 1
        return self.states[self.index], 0.0, False, self.index == len(self.states) - 1, {"success": False}


class ZeroChoice(nn.Module):
    def __init__(self, router):
        super().__init__()
        self.router = router

    def forward(self, *args):
        choice, mean, std = self.router(*args)
        return torch.zeros_like(choice), mean, std


@torch.inference_mode()
def main():
    target.init_runtime()
    from scripts.evaluate_rain import rollout
    from src.runtime.maniskill_fair_inference import FairRuntimeConfig, ObservationBuffer
    results = []
    for refined in [False, True]:
        policy = target.RainPolicy(refined)
        before = target.frozen_hash(policy.models)
        count, steps = 2, 32
        torch.manual_seed(2026111601)
        states = policy.uact.obs_mean + .3 * policy.uact.obs_std * torch.randn(steps + 1, count, 31, device="cuda")
        policy.reset(count, steps)
        batched_actions, choices = [], []
        for step in range(steps):
            action, c = policy.action(states[step], step)
            batched_actions.append(action.clamp(-1, 1).cpu().numpy().copy())
            choices.append(c.cpu().numpy().copy())
        batched_actions, choices = np.asarray(batched_actions), np.asarray(choices)
        for i in range(count):
            replay = FixedObservationReplay(states[:, i].cpu().numpy())
            args = SimpleNamespace(device_object=torch.device("cuda"), max_episode_steps=steps,
                                   aggregation_k=.01, capture_episode_media=False,
                                   capture_episode_trace=True, posthoc_diagnostic=False)
            runtime = FairRuntimeConfig(precision="fp32", backend="eager", warmup_calls=0)
            setup = {"source_buffer": torch.empty(1, policy.flow.config.chunk_horizon, 6, device="cuda"),
                     "zero_transition_bias": torch.zeros(1, 4, device="cuda"),
                     "transition_bias_by_horizon": {8: policy.transition_bias},
                     "router": policy.router if refined else ZeroChoice(policy.router),
                     "refiners": policy.refiners}
            observed = rollout(args, policy.decision, None, policy.mean_only, policy.flow, policy.heads,
                               policy.route, replay, runtime, policy.weights,
                               ObservationBuffer((1, 2, 31), torch.device("cuda")), None,
                               ObservationBuffer((7, 2, 31), torch.device("cuda")), setup, None, seed=9820000 + i)
            reference = np.asarray(replay.actions)
            error = float(np.abs(reference - batched_actions[:, i]).max())
            same_choices = np.array_equal(np.asarray([x["selected_c"] for x in observed["episode_trace"]]), choices[:, i])
            results.append({"policy": policy.label, "replay": i, "steps": steps,
                            "maximum_action_error": error, "same_refinement_choices": bool(same_choices)})
            assert same_choices and error < 2e-5, results[-1]
        assert before == target.frozen_hash(policy.models)
    target.save(target.ROOT / "interface_audit.json", {"status": "PASS", "optimizer_updates": 0,
                "reference": "Author's unmodified scripts.evaluate_rain.rollout on fixed observation histories",
                "adapter_sha256": target.digest(target.ROOT / "evaluate_frozen.py"), "results": results})
    print(json.dumps({"status": "PASS", "results": results}), flush=True)


if __name__ == "__main__":
    main()
