"""Official ManiSkill PPO MLP architecture; explicit zero-column obstacle extension."""
import numpy as np
import torch
from torch import nn
from torch.distributions.normal import Normal


def layer_init(layer, std=np.sqrt(2), bias_const=0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, state_dim=31):
        super().__init__()
        self.critic = nn.Sequential(layer_init(nn.Linear(state_dim, 256)), nn.Tanh(), layer_init(nn.Linear(256, 256)), nn.Tanh(), layer_init(nn.Linear(256, 256)), nn.Tanh(), layer_init(nn.Linear(256, 1)))
        self.actor_mean = nn.Sequential(layer_init(nn.Linear(state_dim, 256)), nn.Tanh(), layer_init(nn.Linear(256, 256)), nn.Tanh(), layer_init(nn.Linear(256, 256)), nn.Tanh(), layer_init(nn.Linear(256, 3), std=0.01*np.sqrt(2)))
        self.actor_logstd = nn.Parameter(torch.ones(1, 3) * -0.5)

    def action(self, state):
        return self.actor_mean(state)

    def sample(self, state, action=None):
        mean = self.actor_mean(state)
        dist = Normal(mean, self.actor_logstd.expand_as(mean).exp())
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(state).squeeze(-1)


def load_official(path, state_dim=31):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Agent(state_dim)
    if state_dim != 31:
        for name in ["actor_mean.0.weight", "critic.0.weight"]:
            old = state[name]
            assert old.shape == (256, 31) and state_dim > 31
            new = torch.zeros(256, state_dim, dtype=old.dtype)
            new[:, :31] = old
            state[name] = new
    model.load_state_dict(state, strict=True)
    return model
