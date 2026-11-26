"""Attention-MADDPG with transformer centralized critic."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from hybrid_dr.algorithms.buffer import MultiAgentReplayBuffer, Transition
from hybrid_dr.models.networks import Actor, AttentionCentralizedCritic, soft_update
from hybrid_dr.utils.device import get_device


class AttentionMADDPG:
    def __init__(
        self,
        obs_dims: list[int],
        act_dims: list[int],
        config: dict[str, Any],
        device: str | None = None,
    ):
        self.obs_dims = obs_dims
        self.act_dims = act_dims
        self.num_agents = len(obs_dims)
        self.gamma = config.get("gamma", 0.99)
        self.tau = config.get("tau", 0.005)
        self.device = torch.device(device) if device else get_device()

        attn_cfg = config.get("attention_critic", {})
        self.actors = [Actor(o, a).to(self.device) for o, a in zip(obs_dims, act_dims)]
        self.target_actors = [copy.deepcopy(ac) for ac in self.actors]

        self.critic = AttentionCentralizedCritic(
            obs_dims,
            act_dims,
            d_model=attn_cfg.get("d_model", 64),
            n_heads=attn_cfg.get("n_heads", 4),
            n_layers=attn_cfg.get("n_layers", 2),
            history_len=attn_cfg.get("history_len", 8),
        ).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)

        lr_a = config.get("actor_lr", 3e-4)
        lr_c = config.get("critic_lr", 3e-4)
        self.actor_opts = [torch.optim.Adam(ac.parameters(), lr=lr_a) for ac in self.actors]
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr_c)
        self.buffer = MultiAgentReplayBuffer(config.get("buffer_size", 50000))

    def select_actions(self, obs: list[np.ndarray], noise_scale: float = 0.1) -> list[np.ndarray]:
        actions = []
        for i, ac in enumerate(self.actors):
            o = torch.tensor(obs[i], dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                a = ac(o).cpu().numpy()[0]
            if noise_scale > 0:
                a = np.clip(a + np.random.normal(0, noise_scale, size=a.shape), -1, 1)
            actions.append(a.astype(np.float32))
        return actions

    def store(self, obs, actions, rewards, next_obs, done) -> None:
        self.buffer.add(Transition(obs, actions, rewards, next_obs, done))

    def update(self, batch_size: int) -> dict[str, float]:
        if len(self.buffer) < batch_size:
            return {}
        batch = self.buffer.sample(batch_size)

        obs_b = [[] for _ in range(self.num_agents)]
        act_b = [[] for _ in range(self.num_agents)]
        nobs_b = [[] for _ in range(self.num_agents)]
        rew_b, done_b = [], []

        for tr in batch:
            for i in range(self.num_agents):
                obs_b[i].append(tr.obs[i])
                act_b[i].append(tr.actions[i])
                nobs_b[i].append(tr.next_obs[i])
            rew_b.append(tr.rewards[0])
            done_b.append(tr.done)

        obs_t = [torch.tensor(np.array(obs_b[i]), dtype=torch.float32, device=self.device) for i in range(self.num_agents)]
        act_t = [torch.tensor(np.array(act_b[i]), dtype=torch.float32, device=self.device) for i in range(self.num_agents)]
        nobs_t = [torch.tensor(np.array(nobs_b[i]), dtype=torch.float32, device=self.device) for i in range(self.num_agents)]
        rew = torch.tensor(rew_b, dtype=torch.float32, device=self.device).unsqueeze(1)
        done = torch.tensor(done_b, dtype=torch.float32, device=self.device).unsqueeze(1)

        with torch.no_grad():
            next_actions = [self.target_actors[i](nobs_t[i]) for i in range(self.num_agents)]
            target_q = self.target_critic(nobs_t, next_actions)
            y = rew + self.gamma * (1 - done) * target_q

        q = self.critic(obs_t, act_t)
        critic_loss = F.mse_loss(q, y)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        actor_losses = []
        for i in range(self.num_agents):
            cur_actions = [
                act_t[j].detach() if j != i else self.actors[i](obs_t[i])
                for j in range(self.num_agents)
            ]
            actor_loss = -self.critic([o.detach() for o in obs_t], cur_actions).mean()
            self.actor_opts[i].zero_grad()
            actor_loss.backward()
            self.actor_opts[i].step()
            actor_losses.append(float(actor_loss.item()))

        soft_update(self.target_critic, self.critic, self.tau)
        for i in range(self.num_agents):
            soft_update(self.target_actors[i], self.actors[i], self.tau)

        return {"critic_loss": float(critic_loss.item()), "actor_loss": float(np.mean(actor_losses))}
