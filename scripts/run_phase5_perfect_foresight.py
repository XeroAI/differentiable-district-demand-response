#!/usr/bin/env python
"""Phase 5 M7: perfect-foresight LP procurement bound on custom-sim traces.

Uses intended ESS physics (charging increases import). Reports gaps vs Suite A
frozen means. Includes a served-energy floor so the LP cannot win by dropping
all flexible load.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.training.trainer import build_env, evaluate_baseline, load_config  # noqa: E402


def capture_traces(env, seed: int) -> dict:
    """Deterministic episode traces with uncertainty noise zeroed."""
    env.config.price_forecast_error = 0.0
    env.config.pv_forecast_error = 0.0
    env.config.occupancy_noise = 0.0
    env.reset(seed=seed)
    T = env.config.episode_steps
    n = env.config.num_households
    prices = np.zeros(T, dtype=float)
    pv = np.zeros((T, n), dtype=float)
    base = env.base_load.copy()
    flex = env.flex_load.copy()
    # Advance by zero actions; record the realized price/PV used by each step.
    for t in range(T):
        # Force obs generation so price_true/pv_true match the step.
        _ = env._get_obs()
        prices[t] = float(env.price_true)
        pv[t] = env.pv_true.astype(float)
        actions = [np.zeros(2, dtype=np.float32) for _ in range(n + 1)]
        # Keep alpha=1, beta=0 for bound (procurement only).
        actions[0] = np.array([0.0, -1.0], dtype=np.float32)
        _, _, done, _ = env.step(actions)
        if done and t < T - 1:
            break
    return {
        "prices": prices,
        "pv": pv,
        "base": base.astype(float),
        "flex": flex.astype(float),
        "ess_cap": float(env.config.ess_capacity_kwh),
        "ess_pmax": float(env.config.ess_max_power_kw),
        "soc0": None,  # filled by caller after reset snapshot
    }


def solve_lp(trace: dict, served_frac: float = 0.90) -> dict:
    """Min sum_t district_import_t * price_t/1000 with ESS + flex curtailment."""
    prices = trace["prices"]
    pv = trace["pv"]
    base = trace["base"]
    flex = trace["flex"]
    T, n = pv.shape
    Pmax = trace["ess_pmax"]
    E = trace["ess_cap"]
    soc0 = trace["soc0"]

    # Variables layout per t,i then district slack:
    # For each (t,i): shift_ti, charge_ti, discharge_ti, grid_ti, soc_ti
    # shift in [0, flex], charge/discharge >=0, grid>=0, soc in [0,1]
    n_var_per = 5
    n_dec = T * n * n_var_per
    # Also peak auxiliary optional — skip; cost only.

    c = np.zeros(n_dec)
    bounds = []
    for t in range(T):
        for i in range(n):
            # shift, charge, discharge, grid, soc
            bounds.append((0.0, float(flex[i])))  # shift: curtail only
            bounds.append((0.0, Pmax))
            bounds.append((0.0, Pmax))
            bounds.append((0.0, None))
            bounds.append((0.0, 1.0))
            # cost on grid
            idx_grid = (t * n + i) * n_var_per + 3
            c[idx_grid] = float(prices[t]) / 1000.0

    A_eq = []
    b_eq = []
    A_ub = []
    b_ub = []

    def vid(t, i, k):
        return (t * n + i) * n_var_per + k

    for t in range(T):
        for i in range(n):
            # Power balance (intended physics):
            # grid >= base + flex - shift - pv + charge - discharge
            # => -shift + charge - discharge - grid <= -(base+flex-pv)
            row = np.zeros(n_dec)
            row[vid(t, i, 0)] = -1.0  # -shift
            row[vid(t, i, 1)] = 1.0  # charge
            row[vid(t, i, 2)] = -1.0  # -discharge
            row[vid(t, i, 3)] = -1.0  # -grid
            A_ub.append(row)
            b_ub.append(-(base[i] + flex[i] - pv[t, i]))

            # SoC dynamics: soc_t = soc_{t-1} + (charge-discharge)/E
            row_e = np.zeros(n_dec)
            row_e[vid(t, i, 4)] = 1.0
            row_e[vid(t, i, 1)] = -1.0 / E
            row_e[vid(t, i, 2)] = 1.0 / E
            if t == 0:
                A_eq.append(row_e)
                b_eq.append(float(soc0[i]))
            else:
                row_e[vid(t - 1, i, 4)] = -1.0
                A_eq.append(row_e)
                b_eq.append(0.0)

    # Served energy floor: sum (base+flex-shift) >= served_frac * sum(base+flex)
    uncon = float(T * (base + flex).sum())
    row_s = np.zeros(n_dec)
    for t in range(T):
        for i in range(n):
            row_s[vid(t, i, 0)] = 1.0  # sum shift <= (1-frac)*uncon
    A_ub.append(row_s)
    b_ub.append((1.0 - served_frac) * uncon)

    res = linprog(
        c,
        A_ub=np.array(A_ub) if A_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        A_eq=np.array(A_eq) if A_eq else None,
        b_eq=np.array(b_eq) if b_eq else None,
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        return {"success": False, "message": res.message, "cost": None}

    x = res.x
    grid = np.zeros((T, n))
    shift = np.zeros((T, n))
    for t in range(T):
        for i in range(n):
            shift[t, i] = x[vid(t, i, 0)]
            grid[t, i] = x[vid(t, i, 3)]
    district = grid.sum(axis=1)
    served = float(T * (base + flex).sum() - shift.sum())
    return {
        "success": True,
        "cost": float(res.fun),
        "peak_kw": float(district.max()),
        "mean_kw": float(district.mean()),
        "energy_grid_import": float(district.sum()),
        "energy_load_served": served,
        "energy_load_unconstrained": uncon,
        "served_frac_realized": served / max(uncon, 1e-9),
    }


def uncontrolled_cost(trace: dict) -> dict:
    """No ESS, no shift, alpha=1."""
    prices = trace["prices"]
    pv = trace["pv"]
    base = trace["base"]
    flex = trace["flex"]
    T, n = pv.shape
    loads = base + flex
    grid = np.maximum(0.0, loads[None, :] - pv)
    district = grid.sum(axis=1)
    cost = float(np.sum(district * prices / 1000.0))
    return {
        "cost": cost,
        "peak_kw": float(district.max()),
        "energy_grid_import": float(district.sum()),
        "energy_load_served": float(T * loads.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--served-frac", type=float, default=0.90)
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    env = build_env(config, seed=args.seed, dr_mode="hybrid", fix_alpha=1.0)

    lp_rows = []
    unc_rows = []
    for ep in range(args.episodes):
        env.config.price_forecast_error = 0.0
        env.config.pv_forecast_error = 0.0
        env.config.occupancy_noise = 0.0
        env.reset(seed=args.seed + ep)
        soc0 = env.soc.copy()
        base = env.base_load.copy()
        flex = env.flex_load.copy()
        T = env.config.episode_steps
        n = env.config.num_households
        prices = np.zeros(T)
        pv = np.zeros((T, n))
        for t in range(T):
            prices[t] = float(env.price_true)
            pv[t] = env.pv_true.astype(float)
            actions = [np.zeros(2, dtype=np.float32) for _ in range(n + 1)]
            actions[0] = np.array([0.0, -1.0], dtype=np.float32)
            env.step(actions)
        trace = {
            "prices": prices,
            "pv": pv,
            "base": base.astype(float),
            "flex": flex.astype(float),
            "ess_cap": float(env.config.ess_capacity_kwh),
            "ess_pmax": float(env.config.ess_max_power_kw),
            "soc0": soc0.astype(float),
        }
        unc = uncontrolled_cost(trace)
        lp = solve_lp(trace, served_frac=args.served_frac)
        unc_rows.append(unc)
        lp_rows.append(lp)
        print(
            f"ep {ep}: uncontrolled={unc['cost']:.2f} LP="
            f"{lp.get('cost')} success={lp.get('success')}"
        )

    main_res = json.loads((ROOT / "results" / "main_results.json").read_text(encoding="utf-8"))
    methods = {}
    for name, row in main_res["methods"].items():
        if "total_cost" in row:
            methods[name] = float(row["total_cost"])

    lp_costs = [r["cost"] for r in lp_rows if r.get("success") and r["cost"] is not None]
    unc_costs = [r["cost"] for r in unc_rows]
    lp_mean = float(np.mean(lp_costs)) if lp_costs else None
    unc_mean = float(np.mean(unc_costs))

    gaps = {}
    if lp_mean is not None:
        for name, cost in methods.items():
            gaps[name] = {
                "suite_a_cost": cost,
                "gap_vs_lp": cost - lp_mean,
                "ratio_vs_lp": cost / max(lp_mean, 1e-9),
            }

    out = {
        "phase": 5,
        "item": "M7",
        "seed": args.seed,
        "episodes": args.episodes,
        "served_frac_floor": args.served_frac,
        "physics_note": (
            "LP uses intended ESS accounting (charge increases import). "
            "Custom-sim RL tables remain under the training environment equations."
        ),
        "adaptive_mpc_note": (
            "Suite A 'adaptive_mpc' is a myopic heuristic: unused horizon, no solver, "
            "forecast error ignored."
        ),
        "uncontrolled_mean_cost": unc_mean,
        "lp_mean_cost": lp_mean,
        "lp_per_episode": lp_rows,
        "uncontrolled_per_episode": unc_rows,
        "suite_a_gaps_vs_lp": gaps,
    }
    path = ROOT / "results" / "phase5_perfect_foresight.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", path)
    print(f"LP mean={lp_mean} uncontrolled mean={unc_mean}")


if __name__ == "__main__":
    main()
