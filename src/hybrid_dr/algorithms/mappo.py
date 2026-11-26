"""Simplified MAPPO for multi-agent hybrid DR."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from hybrid_dr.models.networks import GaussianActor, ValueNet
from hybrid_dr.utils.device import get_device


class MAPPO:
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
        self.gae_lambda = 0.95
        self.clip = 0.2
        self.device = torch.device(device) if device else get_device()

        self.actors = [GaussianActor(o, a).to(self.device) for o, a in zip(obs_dims, act_dims)]
        global_dim = sum(obs_dims)
        self.critic = ValueNet(global_dim).to(self.device)
        self.actor_opts = [torch.optim.Adam(ac.parameters(), lr=config.get("actor_lr", 3e-4)) for ac in self.actors]
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=config.get("critic_lr", 3e-4))
        self.rollout: list[dict] = []

    def select_actions(self, obs: list[np.ndarray]) -> tuple[list[np.ndarray], list[torch.Tensor]]:
        actions, log_probs = [], []
        for i, ac in enumerate(self.actors):
            o = torch.tensor(obs[i], dtype=torch.float32, device=self.device).unsqueeze(0)
            a, lp = ac.sample(o)
            actions.append(a.detach().cpu().numpy()[0].astype(np.float32))
            log_probs.append(lp)
        return actions, log_probs

    def store(self, obs, actions, log_probs, reward, done) -> None:
        self.rollout.append(
            {"obs": obs, "actions": actions, "log_probs": log_probs, "reward": reward, "done": done}
        )

    def update(self) -> dict[str, float]:
        if len(self.rollout) < 4:
            return {}

        rewards = [r["reward"] for r in self.rollout]
        values = []
        for step in self.rollout:
            global_obs = torch.tensor(
                np.concatenate(step["obs"]),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)
            values.append(self.critic(global_obs).item())

        returns = []
        g = 0.0
        for r, d in zip(reversed(rewards), reversed([x["done"] for x in self.rollout])):
            g = r + self.gamma * g * (1 - float(d))
            returns.insert(0, g)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=self.device)

        adv = returns_t - torch.tensor(values, dtype=torch.float32, device=self.device)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        actor_losses = []
        for i in range(self.num_agents):
            logps = torch.cat([step["log_probs"][i] for step in self.rollout])
            loss = -(logps.squeeze() * adv.detach()).mean()
            self.actor_opts[i].zero_grad()
            loss.backward(retain_graph=(i < self.num_agents - 1))
            self.actor_opts[i].step()
            actor_losses.append(float(loss.item()))

        critic_losses = []
        for t, step in enumerate(self.rollout):
            global_obs = torch.tensor(
                np.concatenate(step["obs"]),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)
            v = self.critic(global_obs)
            loss = F.mse_loss(v.squeeze(), returns_t[t])
            self.critic_opt.zero_grad()
            loss.backward()
            self.critic_opt.step()
            critic_losses.append(float(loss.item()))

        self.rollout.clear()
        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
        }
