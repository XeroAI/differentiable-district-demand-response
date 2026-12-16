"""MAPPO with the standard ingredients: clipped surrogate objective, GAE,
several epochs of minibatch updates per rollout, a centralised value function
and return-based reward normalisation.

``mappo.py`` (the earlier simplified variant) is left untouched.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn


def _mlp(inp: int, out: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, out))


class _Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int):
        super().__init__()
        self.net = _mlp(obs_dim, act_dim, hidden)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(torch.tanh(self.net(obs)), self.log_std.exp())


class MAPPOv2:
    def __init__(self, obs_dims: list[int], act_dims: list[int], config: dict[str, Any], device: str = "cpu"):
        self.obs_dims, self.act_dims = obs_dims, act_dims
        self.n = len(obs_dims)
        self.gamma = config.get("gamma", 0.99)
        self.lam = config.get("gae_lambda", 0.95)
        self.clip = config.get("clip", 0.2)
        self.epochs = config.get("epochs", 10)
        self.minibatch = config.get("minibatch", 256)
        self.entropy_coef = config.get("entropy_coef", 0.0)
        self.device = torch.device(device)
        hidden = config.get("hidden", 128)
        self.actors = nn.ModuleList([_Actor(o, a, hidden) for o, a in zip(obs_dims, act_dims)]).to(self.device)
        self.critic = _mlp(sum(obs_dims), 1, hidden).to(self.device)
        self.opt = torch.optim.Adam(list(self.actors.parameters()) + list(self.critic.parameters()),
                                    lr=config.get("lr", 3e-4), eps=1e-5)
        self.ret_var, self.ret_count, self._ret = 1.0, 1e-4, 0.0
        self.episodes: list[dict[str, list]] = []
        self._cur: dict[str, list] = {"obs": [], "act": [], "logp": [], "rew": []}

    # ---------------------------------------------------------------- acting
    @torch.no_grad()
    def select_actions(self, obs: list[np.ndarray], deterministic: bool = False):
        acts, raw, logp = [], [], 0.0
        for i, ac in enumerate(self.actors):
            d = ac.dist(torch.as_tensor(obs[i], dtype=torch.float32, device=self.device))
            a = d.mean if deterministic else d.sample()
            logp += float(d.log_prob(a).sum())
            raw.append(a.cpu().numpy())
            acts.append(np.clip(raw[-1], -1.0, 1.0).astype(np.float64))
        return acts, (raw, logp)

    def store(self, obs, extra, reward: float, done: bool) -> None:
        raw, logp = extra
        # Normalise rewards by the running standard deviation of the discounted return.
        self._ret = self.gamma * self._ret + reward
        self.ret_count += 1
        self.ret_var += (self._ret**2 - self.ret_var) / self.ret_count
        c = self._cur
        c["obs"].append(np.concatenate(obs)); c["act"].append(np.concatenate(raw))
        c["logp"].append(logp); c["rew"].append(reward)
        if done:
            self._ret = 0.0
            self.episodes.append(c)
            self._cur = {"obs": [], "act": [], "logp": [], "rew": []}

    # --------------------------------------------------------------- update
    def update(self) -> dict[str, float]:
        if not self.episodes:
            return {}
        dev = self.device
        scale = float(np.sqrt(self.ret_var) + 1e-8)
        obs_l, act_l, logp_l, adv_l, ret_l = [], [], [], [], []
        for ep in self.episodes:
            obs = torch.as_tensor(np.asarray(ep["obs"]), dtype=torch.float32, device=dev)
            rew = np.asarray(ep["rew"], dtype=np.float64) / scale
            with torch.no_grad():
                v = self.critic(obs).squeeze(-1).cpu().numpy()
            adv = np.zeros_like(rew)
            last = 0.0
            for t in reversed(range(len(rew))):
                nv = v[t + 1] if t + 1 < len(rew) else 0.0  # episodes end at the day boundary
                delta = rew[t] + self.gamma * nv - v[t]
                last = delta + self.gamma * self.lam * last
                adv[t] = last
            obs_l.append(obs); act_l.append(np.asarray(ep["act"])); logp_l.append(ep["logp"])
            adv_l.append(adv); ret_l.append(adv + v)
        self.episodes = []
        obs = torch.cat(obs_l)
        act = torch.as_tensor(np.concatenate(act_l), dtype=torch.float32, device=dev)
        logp_old = torch.as_tensor(np.concatenate(logp_l), dtype=torch.float32, device=dev)
        adv = torch.as_tensor(np.concatenate(adv_l), dtype=torch.float32, device=dev)
        ret = torch.as_tensor(np.concatenate(ret_l), dtype=torch.float32, device=dev)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        o_split = np.cumsum([0] + self.obs_dims)
        a_split = np.cumsum([0] + self.act_dims)
        n = obs.shape[0]
        stats = {}
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=dev)
            for j in range(0, n, self.minibatch):
                ix = perm[j:j + self.minibatch]
                logp, ent = 0.0, 0.0
                for i, ac in enumerate(self.actors):
                    d = ac.dist(obs[ix, o_split[i]:o_split[i + 1]])
                    logp = logp + d.log_prob(act[ix, a_split[i]:a_split[i + 1]]).sum(-1)
                    ent = ent + d.entropy().sum(-1)
                ratio = torch.exp(logp - logp_old[ix])
                pi_loss = -torch.min(ratio * adv[ix], torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv[ix]).mean()
                v_loss = ((self.critic(obs[ix]).squeeze(-1) - ret[ix]) ** 2).mean()
                loss = pi_loss + 0.5 * v_loss - self.entropy_coef * ent.mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actors.parameters()) + list(self.critic.parameters()), 0.5)
                self.opt.step()
                stats = {"policy_loss": float(pi_loss), "value_loss": float(v_loss)}
        return stats
