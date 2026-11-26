"""Neural networks for multi-agent hybrid DR."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class CentralizedCritic(nn.Module):
    """MLP critic over concatenated global state and all actions."""

    def __init__(self, global_obs_dim: int, total_act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(global_obs_dim + total_act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, global_obs: torch.Tensor, all_actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat([global_obs, all_actions], dim=-1)
        return self.net(x)


class AttentionCentralizedCritic(nn.Module):
    """
    Transformer-attention centralized critic for CTDE.
    Each agent embedding attends over peers before Q-value estimation.
    """

    def __init__(
        self,
        obs_dims: list[int],
        act_dims: list[int],
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        history_len: int = 8,
    ):
        super().__init__()
        self.num_agents = len(obs_dims)
        self.history_len = history_len
        self.d_model = d_model

        self.agent_proj = nn.ModuleList(
            [nn.Linear(o + a, d_model) for o, a in zip(obs_dims, act_dims)]
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.num_agents, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        global_obs_dim = sum(obs_dims)
        self.q_head = nn.Sequential(
            nn.Linear(global_obs_dim + d_model, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        obs_list: list[torch.Tensor],
        act_list: list[torch.Tensor],
    ) -> torch.Tensor:
        # obs_list[i]: (B, obs_i), act_list[i]: (B, act_i)
        tokens = []
        for i, (o, a) in enumerate(zip(obs_list, act_list)):
            tokens.append(self.agent_proj[i](torch.cat([o, a], dim=-1)))
        x = torch.stack(tokens, dim=1) + self.pos_emb  # (B, A, d)
        x = self.transformer(x)
        pooled = x.mean(dim=1)
        global_obs = torch.cat(obs_list, dim=-1)
        return self.q_head(torch.cat([global_obs, pooled], dim=-1))


class GaussianActor(nn.Module):
    """Stochastic actor for MAPPO."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(obs)
        mu = torch.tanh(self.mu(h))
        std = self.log_std.exp().expand_as(mu)
        return mu, std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, std = self.forward(obs)
        dist = torch.distributions.Normal(mu, std)
        raw = dist.rsample()
        action = torch.tanh(raw)
        log_prob = dist.log_prob(raw).sum(-1, keepdim=True)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(-1, keepdim=True)
        return action, log_prob


class ValueNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.copy_(tau * sp.data + (1 - tau) * tp.data)
