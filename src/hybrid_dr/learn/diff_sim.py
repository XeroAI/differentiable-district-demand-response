"""Differentiable (PyTorch) replica of ``DistrictEnvV2`` for a batch of days.

It reproduces the environment's physics, cost and observations step by step so
that the daily system cost can be back-propagated to the policy parameters.
``scripts/v2_phase3_finetune.py --check`` verifies that it returns the same cost
as the NumPy environment for the same policy.

The deferral queue is stored per deadline step: ``Q[b, i, d]`` is the energy
(kWh) that household i must serve by step d.  Serving in order of deadline is
the environment's FIFO rule because deadlines never decrease with arrival time.
"""

from __future__ import annotations

import numpy as np
import torch

from hybrid_dr.env.district_env_v2 import PRICE_FC_STEPS, DistrictEnvV2
from hybrid_dr.learn.bound_guided import DistrictPolicy, household_static


def pf(p: torch.Tensor) -> torch.Tensor:
    return torch.log1p(torch.clamp(p, min=0.0) / 50.0)


def make_batch(env: DistrictEnvV2, pairs: list[tuple[int, int]], device: str = "cpu") -> dict[str, torch.Tensor]:
    """Stack the true day data for (day, seed) pairs."""
    keys = ("price", "price_ext", "load", "flex", "pv", "soc0", "terminal")
    rec: dict[str, list] = {k: [] for k in keys}
    for day, seed in pairs:
        env.reset(seed=seed, day=day)
        rec["price"].append(env.day_prices)
        ext = env._price_ext
        full = env.cfg.episode_steps + 2 * PRICE_FC_STEPS
        rec["price_ext"].append(np.concatenate([ext, np.full(full - len(ext), ext[-1])]))
        rec["load"].append(env.load); rec["flex"].append(env.flex); rec["pv"].append(env.pv)
        rec["soc0"].append(env.soc0); rec["terminal"].append(env.terminal_value)
    out = {k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device) for k, v in rec.items()}
    out["static"] = torch.as_tensor(household_static(env), device=device)
    return out


def simulate(policy: DistrictPolicy, env: DistrictEnvV2, b: dict[str, torch.Tensor], *,
             fc_noise: bool = True, generator: torch.Generator | None = None,
             drop_p: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Roll the policy through every day of the batch; returns per-day costs.

    drop_p (one value per day of the batch, optional): probability with which each household misses the
    broadcast at a step; it then keeps the last signal it received.
    """
    c = env.cfg
    T, n, dt, K = c.episode_steps, env.N, c.dt_h, c.max_defer_steps
    B = b["price"].shape[0]
    dev = b["price"].device
    scale = 3.0 * n
    soc = b["soc0"].clone()
    Q = torch.zeros(B, n, T, device=dev)
    peak = torch.zeros(B, device=dev)
    last_G = torch.zeros(B, device=dev)
    sig = torch.zeros(B, 2, device=dev)
    held = torch.zeros(B, n, 2, device=dev)
    energy = torch.zeros(B, device=dev)
    export = torch.zeros(B, device=dev)
    static = b["static"][None].expand(B, -1, -1)
    lead = torch.sqrt(torch.arange(1, PRICE_FC_STEPS + 1, device=dev, dtype=torch.float32))
    for t in range(T):
        ang = 2 * np.pi * (t + 0.5) / T
        s = torch.full((B,), float(np.sin(ang)), device=dev)
        co = torch.full((B,), float(np.cos(ang)), device=dev)
        p = b["price"][:, t]
        load, flex, pv = b["load"][:, :, t], b["flex"][:, :, t], b["pv"][:, :, t]
        q = Q.sum(-1)
        forced = Q[:, :, : t + 1].sum(-1)
        fc = b["price_ext"][:, t + 1 : t + 1 + PRICE_FC_STEPS]
        if fc_noise and c.price_fc_sigma > 0 and not c.noise_off:
            z = torch.randn(fc.shape, device=dev, generator=generator)
            fc = torch.clamp(fc * (1.0 + c.price_fc_sigma * lead * z), min=0.0)
        agg_obs = torch.cat([
            torch.stack([load.sum(1) / scale, pv.sum(1) / scale, pf(p), peak / scale,
                         soc.mean(1) / c.ess_capacity_kwh, q.sum(1) / scale, last_G / scale, s, co], dim=1),
            pf(fc)], dim=1)
        hh_local = torch.stack([
            load / 5.0, flex / 2.0, pv / 5.0, soc / c.ess_capacity_kwh, q / 5.0, forced / 2.0,
            pf(p)[:, None].expand(-1, n), s[:, None].expand(-1, n), co[:, None].expand(-1, n)], dim=-1)
        seen = sig[:, None, :].expand(-1, n, -1)
        if drop_p is not None:
            lost = torch.rand(B, n, 1, device=dev) < drop_p[:, None, None]
            seen = held = torch.where(lost, held, seen)
        a = policy.hh_act(hh_local, seen, static)
        if policy.variant != "none":
            sig = policy.signals(agg_obs)
        # battery
        ch = torch.minimum(torch.relu(a[..., 0]) * c.ess_max_power_kw,
                           torch.clamp((c.ess_capacity_kwh - soc) / (c.ess_eta_c * dt), min=0.0))
        dis = torch.minimum(torch.relu(-a[..., 0]) * c.ess_max_power_kw,
                            torch.clamp(soc * c.ess_eta_d / dt, min=0.0))
        soc = torch.clamp(soc + c.ess_eta_c * ch * dt - dis * dt / c.ess_eta_d, 0.0, c.ess_capacity_kwh)
        # serve from the queue in deadline order, then defer new load
        serve = torch.maximum(0.5 * (a[..., 2] + 1.0) * q, forced)
        cum = torch.cumsum(Q, dim=-1)
        cum = cum - torch.minimum(cum, serve[..., None])
        Q = torch.diff(cum, dim=-1, prepend=torch.zeros_like(cum[..., :1]))
        defer_kw = torch.zeros_like(load)
        if t < T - 1:
            defer_kw = 0.5 * (a[..., 1] + 1.0) * flex
            add = torch.zeros_like(Q)
            add[:, :, min(t + K, T - 1)] = defer_kw * dt
            Q = Q + add
        net = (load - defer_kw + serve / dt - pv + ch - dis).sum(1)
        G = torch.relu(net)
        export = export + torch.relu(-net) * dt
        energy = energy + G * dt * p / 1000.0
        peak = torch.maximum(peak, G)
        last_G = G
    peak_cost = c.demand_charge_aud_per_kw_day * peak
    terminal = b["terminal"] * (soc - b["soc0"]).sum(1)
    return {"cost": energy + peak_cost - terminal, "energy": energy, "peak_cost": peak_cost,
            "terminal": terminal, "export": export, "queue_end": Q.sum((1, 2))}
