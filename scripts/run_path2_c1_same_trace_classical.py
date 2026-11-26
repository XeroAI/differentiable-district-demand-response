#!/usr/bin/env python
"""Path-2 M1: same-trace wholesale rho for classical baselines (RBC, heuristic, MPC).

Uses the same LP episode seeds as run_path2_c1_same_trace_rho.py (base 42 + ep,
noise off). Classical controllers need no checkpoints.

Writes results/path2/c1/same_trace_rho_classical.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from path2_common import PATH2_DIR, boot_iqm, ensure_dirs, rho, write_json  # noqa: E402
from run_phase5_perfect_foresight import solve_lp  # noqa: E402
from hybrid_dr.baselines.adaptive_mpc import AdaptiveMPC  # noqa: E402
from hybrid_dr.baselines.rbc import RuleBasedController  # noqa: E402
from hybrid_dr.baselines.short_horizon_mpc import ShortHorizonMPC  # noqa: E402
from hybrid_dr.training.trainer import build_env, load_config  # noqa: E402
from hybrid_dr.utils.device import print_device_info  # noqa: E402

TRACKS = {
    "suite_e_synthetic": "configs/phase6.yaml",
    "real_nsw1": "configs/phase6_real_prices.yaml",
}

BASELINES = ("rbc", "adaptive_mpc", "short_horizon_mpc")


def disable_noise(env) -> None:
    env.config.price_forecast_error = 0.0
    env.config.pv_forecast_error = 0.0
    env.config.occupancy_noise = 0.0


def make_policy(name: str, env, config: dict):
    n = env.config.num_households
    if name == "rbc":
        ctrl = RuleBasedController()
        return lambda obs: ctrl.select_actions(obs, n)
    if name == "adaptive_mpc":
        ctrl = AdaptiveMPC()
        return lambda obs: ctrl.select_actions(obs, n)
    if name == "short_horizon_mpc":
        env_cfg = config.get("environment", {})
        ctrl = ShortHorizonMPC(
            horizon=int(env_cfg.get("mpc_horizon", 6)),
            ess_capacity_kwh=float(env_cfg.get("ess_capacity_kwh", 13.5)),
            ess_max_power_kw=float(env_cfg.get("ess_max_power_kw", 5.0)),
            served_floor=float(env_cfg.get("served_energy_floor", 0.90) or 0.90),
            peak_weight=float(env_cfg.get("mpc_peak_weight", 5.0)),
            max_grid_import_kw=float(env_cfg.get("max_grid_import_kw", 50.0)),
            soft_peak_frac=float(env_cfg.get("mpc_soft_peak_frac", 0.85)),
        )
        return lambda obs: ctrl.select_actions(obs, n)
    raise ValueError(name)


def capture_trace_and_lp(env, ep_seed: int, phi: float) -> tuple[dict, dict]:
    """Reset episode, solve LP on captured endowments/prices (noise off)."""
    disable_noise(env)
    env.reset(seed=ep_seed)
    soc0 = env.soc.copy()
    base = env.base_load.copy()
    flex = env.flex_load.copy()
    T = env.config.episode_steps
    n = env.config.num_households
    prices = np.zeros(T)
    pv = np.zeros((T, n))
    # Probe price/PV along a zero-action walk then reset for true rollout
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
    lp = solve_lp(trace, served_frac=phi)
    return trace, lp


def rollout(env, policy, ep_seed: int) -> dict:
    disable_noise(env)
    obs = env.reset(seed=ep_seed)
    done = False
    while not done:
        obs, _, done, _ = env.step(policy(obs))
    return env.episode_summary()


def aggregate(cells: list[dict], phi: float) -> dict:
    cw = np.array([c["wholesale_cost"] for c in cells], dtype=float)
    cr = np.array([c["gross_cost"] for c in cells], dtype=float)
    rw = np.array([c["rho_w"] for c in cells], dtype=float)
    served = np.array([c["served_frac"] for c in cells], dtype=float)
    alphas = np.array([c["alpha_mean"] for c in cells], dtype=float)
    strict = np.array([c["strict"] for c in cells], dtype=float)
    return {
        "n_cells": len(cells),
        "cost_basis": "wholesale",
        "wholesale_cost_stats": boot_iqm(cw),
        "retail_cost_stats": boot_iqm(cr),
        "rho_w_stats": boot_iqm(rw),
        "alpha_mean": float(np.mean(alphas)),
        "served_frac_mean": float(np.mean(served)),
        "frac_served_ge_phi": float(np.mean(served >= phi)),
        "frac_admissible_strict": float(np.mean(strict)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--phi", type=float, default=0.90)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    print_device_info()
    n_eps = 5 if args.quick else args.episodes
    phi = args.phi

    cells: list[dict] = []
    for track, cfg_rel in TRACKS.items():
        config = load_config(ROOT / cfg_rel)
        # Force H=6 for MPC as required by review M1
        config.setdefault("environment", {})["mpc_horizon"] = 6
        env = build_env(config, seed=args.base_seed, dr_mode="hybrid")
        for name in BASELINES:
            print(f"=== {track} {name} ===")
            policy = make_policy(name, env, config)
            for e in range(n_eps):
                ep_seed = args.base_seed + e
                _, lp = capture_trace_and_lp(env, ep_seed, phi)
                summary = rollout(env, policy, ep_seed)
                lp_cost = lp.get("cost")
                cw = float(summary["wholesale_cost"])
                cr = float(summary.get("gross_cost", summary.get("total_cost")))
                rw = rho(cw, lp_cost)
                served = float(summary.get("served_frac_mean", 1.0))
                strict = bool(rw is not None and rw >= 1.0 and served >= phi)
                cells.append(
                    {
                        "track": track,
                        "algorithm": name,
                        "ep_seed": ep_seed,
                        "wholesale_cost": cw,
                        "gross_cost": cr,
                        "lp_cost": lp_cost,
                        "rho_w": rw,
                        "alpha_mean": float(summary.get("alpha_mean", 1.0)),
                        "beta_mean": float(summary.get("beta_mean", 0.0)),
                        "incentive_paid": float(summary.get("incentive_paid", 0.0)),
                        "served_frac": served,
                        "strict": strict,
                    }
                )
                print(
                    f"  ep{e}: Cw={cw:.2f} Cr={cr:.2f} LP={lp_cost} "
                    f"rho_w={rw} strict={strict}"
                )

    aggregates = {}
    for track in TRACKS:
        for name in BASELINES:
            sub = [c for c in cells if c["track"] == track and c["algorithm"] == name]
            if sub:
                aggregates[f"{track}__{name}"] = aggregate(sub, phi)

    out = {
        "study": "path2_c1_same_trace_classical_wholesale",
        "protocol": "Same-trace LP episodes; classical baselines; H=6 MPC",
        "phi": phi,
        "n_episodes": n_eps,
        "base_seed": args.base_seed,
        "baselines": list(BASELINES),
        "cells": cells,
        "aggregates": aggregates,
    }
    path = PATH2_DIR / "c1" / "same_trace_rho_classical.json"
    write_json(path, out)
    print("Wrote", path)
    for k, v in sorted(aggregates.items()):
        rs = v["rho_w_stats"]
        print(
            f"{k}: IQM rho_w={rs['iqm']:.3f} "
            f"[{rs['iqm_boot_lo']:.3f},{rs['iqm_boot_hi']:.3f}] "
            f"strict={100*v['frac_admissible_strict']:.0f}% "
            f"a={v['alpha_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
