"""Bound-guided decentralised policies for the version-2 district environment.

The perfect-foresight LP (``hybrid_dr.optim.district_lp``) is used as a teacher.
At every visited state the LP is solved for the rest of the day; its first-step
decisions label the household actions, and its solution labels the two
aggregator signals:

* signal 0 (price multiplier): next-step price relative to the LP's shadow
  price of stored energy (positive: energy is expensive now, discharge/defer;
  negative: energy is cheap now, charge/serve);
* signal 1 (incentive rate): whether the next step sits at the LP's daily peak.

Households act on local observations plus the two broadcast signals (received
with a one-step delay).  One network is shared by all households.

Signal variants:
  none  households receive no signals (independent local control)
  lp    aggregator is supervised with the LP-derived targets above
  e2e   aggregator is trained only through the household imitation loss
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from hybrid_dr.env.district_env_v2 import DistrictEnvV2, price_feature
from hybrid_dr.optim.district_lp import lp_step_to_actions, solve_from_state

VARIANTS = ("none", "lp", "e2e")
HH_LOCAL = 9  # household observation entries before the two signal entries
STATIC_DIM = 3


def household_static(env: DistrictEnvV2) -> np.ndarray:
    """Fixed per-household descriptors appended to the shared network's input."""
    return np.stack(
        [env.hh_daily_kwh / 30.0, env.hh_pv_kw / 4.0, env.hh_flex_share / 0.35], axis=1
    ).astype(np.float32)


def _mlp(inp: int, out: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out)
    )


class DistrictPolicy(nn.Module):
    def __init__(self, agg_dim: int = 21, hidden: int = 128, variant: str = "lp"):
        super().__init__()
        assert variant in VARIANTS
        self.variant = variant
        self.agg_dim, self.hidden = agg_dim, hidden
        self.agg = _mlp(agg_dim, 2, hidden)
        self.hh = _mlp(HH_LOCAL + 2 + STATIC_DIM, 3, hidden)

    def agg_raw(self, agg_obs: torch.Tensor) -> torch.Tensor:
        """Aggregator action in [-1, 1]^2 (what is passed to the env)."""
        return torch.tanh(self.agg(agg_obs))

    def signals(self, agg_obs: torch.Tensor) -> torch.Tensor:
        """Signals as households observe them: [alpha feature in [-1,1], beta in [0,1]]."""
        raw = self.agg_raw(agg_obs)
        return torch.stack([raw[..., 0], 0.5 * (raw[..., 1] + 1.0)], dim=-1)

    def hh_act(self, hh_local: torch.Tensor, sig: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        if self.variant == "none":
            sig = torch.zeros_like(sig)
        return torch.tanh(self.hh(torch.cat([hh_local, sig, static], dim=-1)))

    # ------------------------------------------------------------- inference
    @torch.no_grad()
    def act(self, obs: list[np.ndarray], static: np.ndarray) -> list[np.ndarray]:
        agg = self.agg_raw(torch.as_tensor(obs[0])[None])[0].numpy()
        if self.variant == "none":
            agg = np.zeros(2, dtype=np.float32)
        hh = torch.as_tensor(np.stack(obs[1:]))
        a = self.hh_act(hh[:, :HH_LOCAL], hh[:, HH_LOCAL:], torch.as_tensor(static)).numpy()
        return [agg.astype(np.float64)] + [a[i].astype(np.float64) for i in range(a.shape[0])]

    def blob(self) -> dict[str, Any]:
        return {"variant": self.variant, "agg_dim": self.agg_dim, "hidden": self.hidden,
                "state": {k: v.cpu() for k, v in self.state_dict().items()}}

    @staticmethod
    def from_blob(b: dict[str, Any]) -> "DistrictPolicy":
        p = DistrictPolicy(b["agg_dim"], b["hidden"], b["variant"])
        p.load_state_dict(b["state"])
        p.eval()
        return p


# ---------------------------------------------------------------- teacher
def teacher_labels(env: DistrictEnvV2, sol: dict[str, Any]) -> dict[str, np.ndarray]:
    """Labels for the env's current step from an LP solved at the current state."""
    c = env.cfg
    t, T = env.t, c.episode_steps
    acts = lp_step_to_actions(env, sol, 0)
    q = env.queue_kwh()
    mask = np.ones((env.N, 3), dtype=np.float32)
    mask[:, 1] = (env.flex[:, t] > 1e-9) & (t < T - 1)
    mask[:, 2] = q > 1e-9
    if t < T - 1:
        lam = float(np.mean(sol["storage_value"][:, 1])) * 1000.0  # AUD/MWh
        s0 = float(np.clip(price_feature(env.day_prices[t + 1]) - price_feature(lam), -1.0, 1.0))
        at_peak = float(sol["peak"] > 1e-6 and sol["G"][1] >= sol["peak"] - 1e-6)
        sig, sig_mask = np.array([s0, at_peak], dtype=np.float32), 1.0
    else:
        sig, sig_mask = np.zeros(2, dtype=np.float32), 0.0
    return {"act": np.stack(acts[1:]).astype(np.float32), "mask": mask, "sig": sig, "sig_mask": sig_mask,
            "teacher_actions": acts}


def collect_day(env: DistrictEnvV2, day: int, seed: int, policy: DistrictPolicy | None) -> dict[str, np.ndarray]:
    """Roll out one day.  ``policy=None`` executes the teacher; otherwise the
    learner acts and the teacher only labels the visited states (DAgger)."""
    obs = env.reset(seed=seed, day=day)
    static = household_static(env)
    rec: dict[str, list] = {k: [] for k in
                            ("agg", "prev_agg", "first", "hh", "act", "mask", "sig", "sig_mask")}
    prev_agg = np.zeros_like(obs[0])
    done = False
    while not done:
        sol = solve_from_state(env)
        if not sol["ok"]:  # rare solver failure: act without recording a label
            idle = [np.zeros(2)] + [np.array([0.0, -1.0, -1.0]) for _ in range(env.N)]
            prev_agg = obs[0]
            obs, _, done, _ = env.step(idle if policy is None else policy.act(obs, static))
            continue
        lab = teacher_labels(env, sol)
        rec["agg"].append(obs[0]); rec["prev_agg"].append(prev_agg); rec["first"].append(float(env.t == 0))
        rec["hh"].append(np.stack(obs[1:])[:, :HH_LOCAL])
        for k in ("act", "mask", "sig", "sig_mask"):
            rec[k].append(lab[k])
        actions = lab["teacher_actions"] if policy is None else policy.act(obs, static)
        prev_agg = obs[0]
        obs, _, done, _ = env.step(actions)
    out = {k: np.asarray(v, dtype=np.float32) for k, v in rec.items()}
    out["static"] = np.broadcast_to(static, (len(rec["agg"]),) + static.shape).copy()
    out["cost"] = np.float64(env.episode_summary()["system_cost"])
    return out


def concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "cost"}


# --------------------------------------------------------------- training
def train(policy: DistrictPolicy, data: dict[str, np.ndarray], *, epochs: int, lr: float = 1e-3,
          batch: int = 512, device: str = "cpu", seed: int = 0) -> dict[str, float]:
    torch.manual_seed(seed)
    policy.to(device).train()
    d = {k: torch.as_tensor(v, device=device) for k, v in data.items()}
    n = d["agg"].shape[0]
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * ((n + batch - 1) // batch)))
    last = {}
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        tot_h = tot_a = 0.0
        for j in range(0, n, batch):
            ix = perm[j:j + batch]
            sig = policy.signals(d["prev_agg"][ix]) * (1.0 - d["first"][ix])[:, None]
            loss_a = torch.zeros((), device=device)
            if policy.variant == "lp":
                pred = policy.signals(d["agg"][ix])
                m = d["sig_mask"][ix][:, None]
                loss_a = (((pred - d["sig"][ix]) ** 2) * m).sum() / m.sum().clamp(min=1.0) / 2.0
                sig = sig.detach()
            N = d["hh"].shape[1]
            a = policy.hh_act(d["hh"][ix], sig[:, None, :].expand(-1, N, -1), d["static"][ix])
            m = d["mask"][ix]
            loss_h = (((a - d["act"][ix]) ** 2) * m).sum() / m.sum().clamp(min=1.0)
            opt.zero_grad()
            (loss_h + loss_a).backward()
            opt.step()
            sched.step()
            tot_h += float(loss_h) * len(ix)
            tot_a += float(loss_a) * len(ix)
        last = {"loss_household": tot_h / n, "loss_signal": tot_a / n}
    policy.to("cpu").eval()
    return last


def rollout_cost(env: DistrictEnvV2, policy: DistrictPolicy, day: int, seed: int) -> dict[str, float]:
    obs = env.reset(seed=seed, day=day)
    static = household_static(env)
    done = False
    while not done:
        obs, _, done, _ = env.step(policy.act(obs, static))
    return env.episode_summary()
