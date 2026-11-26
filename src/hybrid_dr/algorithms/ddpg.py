"""Single-agent DDPG treating district as one controller (ablation)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from hybrid_dr.models.networks import MLP, Actor, soft_update
from hybrid_dr.utils.device import get_device


class SingleAgentDDPG:
    """Flatten multi-agent control into one policy for single-agent ablation."""

    def __init__(self, obs_dim: int, act_dim: int, config: dict[str, Any], device: str | None = None):
        self.gamma = config.get("gamma", 0.99)
        self.tau = config.get("tau", 0.005)
        self.device = torch.device(device) if device else get_device()
        self.actor = Actor(obs_dim, act_dim).to(self.device)
        self.target_actor = Actor(obs_dim, act_dim).to(self.device)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.critic = MLP(obs_dim + act_dim, 1).to(self.device)
        self.target_critic = MLP(obs_dim + act_dim, 1).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.get("actor_lr", 3e-4))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=config.get("critic_lr", 3e-4))
        self.buffer: list[tuple] = []
        self.capacity = config.get("buffer_size", 50000)

    def select_action(self, obs: np.ndarray, noise_scale: float = 0.1) -> np.ndarray:
        o = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            a = self.actor(o).cpu().numpy()[0]
        if noise_scale > 0:
            a = np.clip(a + np.random.normal(0, noise_scale, size=a.shape), -1, 1)
        return a.astype(np.float32)

    def store(self, obs, action, reward, next_obs, done) -> None:
        self.buffer.append((obs, action, reward, next_obs, done))
        if len(self.buffer) > self.capacity:
            self.buffer.pop(0)

    def update(self, batch_size: int) -> dict[str, float]:
        if len(self.buffer) < batch_size:
            return {}
        idx = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in idx]
        obs = torch.tensor(np.array([b[0] for b in batch]), dtype=torch.float32, device=self.device)
        act = torch.tensor(np.array([b[1] for b in batch]), dtype=torch.float32, device=self.device)
        rew = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=self.device).unsqueeze(1)
        nobs = torch.tensor(np.array([b[3] for b in batch]), dtype=torch.float32, device=self.device)
        done = torch.tensor([b[4] for b in batch], dtype=torch.float32, device=self.device).unsqueeze(1)

        with torch.no_grad():
            na = self.target_actor(nobs)
            target_q = self.target_critic(torch.cat([nobs, na], dim=-1))
            y = rew + self.gamma * (1 - done) * target_q

        q = self.critic(torch.cat([obs, act], dim=-1))
        critic_loss = F.mse_loss(q, y)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        na = self.actor(obs)
        actor_loss = -self.critic(torch.cat([obs, na], dim=-1)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        soft_update(self.target_critic, self.critic, self.tau)
        soft_update(self.target_actor, self.actor, self.tau)
        return {"critic_loss": float(critic_loss.item()), "actor_loss": float(actor_loss.item())}
