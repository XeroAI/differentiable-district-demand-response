"""Classical baselines for the version-2 district environment.

All controllers expose ``act(env) -> list[np.ndarray]`` and may read the env's
current state and its (noisy) forecasts, never its true future values.
"""

from __future__ import annotations

import numpy as np

from hybrid_dr.optim.district_lp import lp_step_to_actions, solve_district_lp


def _idle(env) -> list[np.ndarray]:
    return [np.zeros(2)] + [np.array([0.0, -1.0, -1.0]) for _ in range(env.N)]


class NoControl:
    """No battery use and no load deferral."""

    name = "no_control"

    def reset(self, env) -> None:
        pass

    def act(self, env) -> list[np.ndarray]:
        return _idle(env)


class SelfConsumption:
    """Greedy PV self-consumption: charge on household surplus, discharge on deficit."""

    name = "self_consumption"

    def reset(self, env) -> None:
        pass

    def act(self, env) -> list[np.ndarray]:
        acts = _idle(env)
        pmax = env.cfg.ess_max_power_kw
        for i in range(env.N):
            net = env.load[i, env.t] - env.pv[i, env.t]
            acts[i + 1][0] = float(np.clip(-net / pmax, -1.0, 1.0))
        return acts


class RuleBased:
    """Price-aware rule-based control.

    Battery: charge on PV surplus; hold stored energy while the price is below the
    day's running mean; discharge to cover the deficit when the price is above it
    or during the evening peak.  Flexible load: defer when the price is high,
    serve the queue when it is low.
    """

    name = "rbc"

    def reset(self, env) -> None:
        self._seen: list[float] = []

    def act(self, env) -> list[np.ndarray]:
        c = env.cfg
        t = env.t
        p = float(env.day_prices[t])
        self._seen.append(p)
        ref = float(np.mean(self._seen))
        hour = (t + 0.5) * c.dt_h
        acts = _idle(env)
        for i in range(env.N):
            net = env.load[i, t] - env.pv[i, t]
            if net < 0:
                u = -net / c.ess_max_power_kw  # store PV surplus
            elif p >= ref or 17 <= hour <= 22:
                u = -net / c.ess_max_power_kw  # cover the deficit from the battery
            else:
                u = 0.0  # cheap period: keep stored energy for later
            acts[i + 1][0] = float(np.clip(u, -1.0, 1.0))
            if p > 1.2 * ref:
                acts[i + 1][1] = 1.0  # defer all flexible load
            elif p < ref:
                acts[i + 1][2] = -0.5  # serve a quarter of the queue per step (no rebound spike)
        return acts


class RecedingHorizonMPC:
    """Centralised receding-horizon LP using the env's noisy forecasts."""

    def __init__(self, horizon: int = 6):
        self.horizon = int(horizon)
        self.name = f"mpc_h{self.horizon}"

    def reset(self, env) -> None:
        self._seen: list[float] = []

    def act(self, env) -> list[np.ndarray]:
        c = env.cfg
        fc = env.forecast(self.horizon)
        H = fc["price"].shape[0]
        flex = fc["flex_share"][:, None] * fc["load"]
        # Stored energy at the end of the horizon is valued at the median of the
        # prices seen so far today and the forecast (the env settles at the day median).
        self._seen.append(float(env.day_prices[env.t]))
        value_ref = float(np.median(np.concatenate([self._seen[:-1], fc["price"]])))
        sol = solve_district_lp(
            fc["price"], fc["load"], flex, fc["pv"], env.soc.copy(), env.queue_kwh(), env.due_cumulative(H),
            dt=c.dt_h, ess_capacity=c.ess_capacity_kwh, ess_pmax=c.ess_max_power_kw,
            eta_c=c.ess_eta_c, eta_d=c.ess_eta_d, max_defer_steps=c.max_defer_steps,
            demand_charge=c.demand_charge_aud_per_kw_day, peak0=env.running_peak,
            terminal_value=c.ess_eta_d * value_ref / 1000.0,
            empty_queue_at_end=bool(fc["reaches_day_end"]),
        )
        if not sol["ok"]:
            return _idle(env)
        return lp_step_to_actions(env, sol, 0)
