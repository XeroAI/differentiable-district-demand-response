"""Linear programme for the version-2 district environment.

The same builder serves two purposes:

* ``solve_day(env)``: perfect-foresight optimum for the env's current day
  (true prices, load and PV).  Because every environment trajectory satisfies
  these constraints, the optimum is a lower bound on the system cost of any
  controller on that day.
* ``solve_district_lp(...)`` with a shorter horizon and forecast inputs: the
  optimisation inside the receding-horizon MPC baseline.

Variables, per household i and step k (H steps):
  c  charge power (kW)          d  discharge power delivered (kW)
  f  deferred power (kW)        r  served-back power (kW)
  s  stored energy (kWh), k = 0..H      q  deferral queue (kWh), k = 0..H
District:  G_k import (kW), P peak (kW).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def solve_district_lp(
    price: np.ndarray,  # [H] AUD/MWh
    load: np.ndarray,  # [N, H] kW (total load before deferral)
    flex: np.ndarray,  # [N, H] kW deferrable part of load
    pv: np.ndarray,  # [N, H] kW
    s0: np.ndarray,  # [N] kWh
    q0: np.ndarray,  # [N] kWh already in the queue
    due_cum: np.ndarray,  # [N, H] kWh of existing queue that must be served by step k
    *,
    dt: float,
    ess_capacity: float,
    ess_pmax: float,
    eta_c: float,
    eta_d: float,
    max_defer_steps: int,
    demand_charge: float,
    peak0: float,
    terminal_value: float,  # AUD per stored kWh at the end of the horizon
    empty_queue_at_end: bool,
    eps: float = 1e-7,
) -> dict[str, Any]:
    price = np.asarray(price, dtype=np.float64)
    N, H = load.shape
    K = int(max_defer_steps)
    B = 4 * H + 2 * (H + 1)
    nv = N * B + H + 1

    def ic(i, k): return i * B + k
    def idd(i, k): return i * B + H + k
    def iff(i, k): return i * B + 2 * H + k
    def ir(i, k): return i * B + 3 * H + k
    def isoc(i, k): return i * B + 4 * H + k
    def iq(i, k): return i * B + 4 * H + (H + 1) + k
    def ig(k): return N * B + k
    ip = N * B + H

    cost = np.zeros(nv)
    lb = np.zeros(nv)
    ub = np.full(nv, np.inf)
    for i in range(N):
        for k in range(H):
            ub[ic(i, k)] = ess_pmax
            ub[idd(i, k)] = ess_pmax
            ub[iff(i, k)] = max(0.0, float(flex[i, k]))
            cost[[ic(i, k), idd(i, k), iff(i, k), ir(i, k)]] = eps
        ub[isoc(i, 0) : isoc(i, H) + 1] = ess_capacity
        lb[isoc(i, 0)] = ub[isoc(i, 0)] = float(np.clip(s0[i], 0.0, ess_capacity))
        lb[iq(i, 0)] = ub[iq(i, 0)] = float(max(q0[i], 0.0))
        if empty_queue_at_end:
            ub[iq(i, H)] = 0.0
            ub[iff(i, H - 1)] = 0.0
        cost[isoc(i, H)] = -terminal_value
    for k in range(H):
        cost[ig(k)] = price[k] * dt / 1000.0
    cost[ip] = demand_charge
    lb[ip] = max(0.0, float(peak0))

    er, ec, ev, eb = [], [], [], []  # equalities
    ur, uc, uv, ub_rhs = [], [], [], []  # inequalities  A x <= b
    ne = nu = 0
    row_soc = np.zeros((N, H), dtype=int)
    row_peak = np.zeros(H, dtype=int)
    for i in range(N):
        for k in range(H):
            # s_{k+1} - s_k - eta_c dt c + dt/eta_d d = 0
            row_soc[i, k] = ne
            er += [ne] * 4
            ec += [isoc(i, k + 1), isoc(i, k), ic(i, k), idd(i, k)]
            ev += [1.0, -1.0, -eta_c * dt, dt / eta_d]
            eb.append(0.0)
            ne += 1
            # q_{k+1} - q_k - dt f + dt r = 0
            er += [ne] * 4
            ec += [iq(i, k + 1), iq(i, k), iff(i, k), ir(i, k)]
            ev += [1.0, -1.0, -dt, dt]
            eb.append(0.0)
            ne += 1
            # served energy cannot exceed the queue at the start of the step
            ur += [nu, nu]
            uc += [ir(i, k), iq(i, k)]
            uv += [dt, -1.0]
            ub_rhs.append(0.0)
            nu += 1
            # deadline: dt*sum_{j<=k} r_j >= due_cum[k] + dt*sum_{j<=k-K} f_j
            n_f = k - K + 1
            if n_f > 0 or due_cum[i, k] > 0:
                for j in range(k + 1):
                    ur.append(nu); uc.append(ir(i, j)); uv.append(-dt)
                for j in range(max(0, n_f)):
                    ur.append(nu); uc.append(iff(i, j)); uv.append(dt)
                ub_rhs.append(-float(due_cum[i, k]))
                nu += 1
    for k in range(H):
        # sum_i(-f + r + c - d) - G <= -sum_i(load - pv)
        for i in range(N):
            ur += [nu] * 4
            uc += [iff(i, k), ir(i, k), ic(i, k), idd(i, k)]
            uv += [-1.0, 1.0, 1.0, -1.0]
        ur.append(nu); uc.append(ig(k)); uv.append(-1.0)
        ub_rhs.append(-float((load[:, k] - pv[:, k]).sum()))
        nu += 1
        # G_k - P <= 0
        row_peak[k] = nu
        ur += [nu, nu]
        uc += [ig(k), ip]
        uv += [1.0, -1.0]
        ub_rhs.append(0.0)
        nu += 1

    A_eq = coo_matrix((ev, (er, ec)), shape=(ne, nv)).tocsr()
    A_ub = coo_matrix((uv, (ur, uc)), shape=(nu, nv)).tocsr()
    # HiGHS occasionally stops with an unknown status on a degenerate instance;
    # retry with the other algorithms before giving up.
    for method in ("highs", "highs-ipm", "highs-ds"):
        res = linprog(
            cost,
            A_ub=A_ub,
            b_ub=np.array(ub_rhs),
            A_eq=A_eq,
            b_eq=np.array(eb),
            bounds=np.column_stack([lb, ub]),
            method=method,
        )
        if res.status == 0:
            break
    if res.status != 0:
        return {"ok": False, "message": res.message}
    x = res.x

    def grab(fn, n):
        return np.array([[x[fn(i, k)] for k in range(n)] for i in range(N)])

    c_, d_, f_, r_ = grab(ic, H), grab(idd, H), grab(iff, H), grab(ir, H)
    s_, q_ = grab(isoc, H + 1), grab(iq, H + 1)
    G = x[N * B : N * B + H]
    P = float(x[ip])
    energy_cost = float((price * dt / 1000.0 * G).sum())
    peak_cost = demand_charge * P
    terminal_credit = terminal_value * float((s_[:, -1] - s_[:, 0]).sum())
    # Duals: value of one extra stored kWh after step k (AUD/kWh), and the share
    # of the demand charge carried by step k.
    storage_value = -np.asarray(res.eqlin.marginals)[row_soc]
    peak_dual = -np.asarray(res.ineqlin.marginals)[row_peak]
    return {
        "ok": True,
        "storage_value": storage_value, "peak_dual": peak_dual,
        "charge": c_, "discharge": d_, "defer": f_, "serve": r_,
        "soc": s_, "queue": q_, "G": G, "peak": P,
        "energy_cost": energy_cost,
        "peak_cost": float(peak_cost),
        "terminal_credit": terminal_credit,
        "system_cost": energy_cost + float(peak_cost) - terminal_credit,
    }


def solve_day(env, eps: float = 1e-7) -> dict[str, Any]:
    """Perfect-foresight optimum for the env's current day, from its reset state."""
    c = env.cfg
    N, T = env.N, c.episode_steps
    return solve_district_lp(
        env.day_prices, env.load, env.flex, env.pv, env.soc0, np.zeros(N), np.zeros((N, T)),
        dt=c.dt_h, ess_capacity=c.ess_capacity_kwh, ess_pmax=c.ess_max_power_kw,
        eta_c=c.ess_eta_c, eta_d=c.ess_eta_d, max_defer_steps=c.max_defer_steps,
        demand_charge=c.demand_charge_aud_per_kw_day, peak0=0.0,
        terminal_value=env.terminal_value, empty_queue_at_end=True, eps=eps,
    )


def solve_from_state(env, eps: float = 1e-7) -> dict[str, Any]:
    """Perfect-foresight optimum for the rest of the day from the env's current state."""
    c = env.cfg
    t, T = env.t, c.episode_steps
    H = T - t
    return solve_district_lp(
        env.day_prices[t:], env.load[:, t:], env.flex[:, t:], env.pv[:, t:], env.soc.copy(),
        env.queue_kwh(), env.due_cumulative(H),
        dt=c.dt_h, ess_capacity=c.ess_capacity_kwh, ess_pmax=c.ess_max_power_kw,
        eta_c=c.ess_eta_c, eta_d=c.ess_eta_d, max_defer_steps=c.max_defer_steps,
        demand_charge=c.demand_charge_aud_per_kw_day, peak0=env.running_peak,
        terminal_value=env.terminal_value, empty_queue_at_end=True, eps=eps,
    )


def lp_step_to_actions(env, sol: dict[str, Any], k: int) -> list[np.ndarray]:
    """Map step k of an LP solution to env actions (given the env's current queue)."""
    c = env.cfg
    acts: list[np.ndarray] = [np.zeros(2, dtype=np.float32)]
    q = env.queue_kwh()
    for i in range(env.N):
        u_ess = (sol["charge"][i, k] - sol["discharge"][i, k]) / c.ess_max_power_kw
        fl = env.flex[i, env.t]
        u_def = 2.0 * (sol["defer"][i, k] / fl) - 1.0 if fl > 1e-9 else -1.0
        u_srv = 2.0 * (sol["serve"][i, k] * c.dt_h / q[i]) - 1.0 if q[i] > 1e-9 else -1.0
        acts.append(np.clip(np.array([u_ess, u_def, u_srv]), -1.0, 1.0).astype(np.float64))
    return acts
