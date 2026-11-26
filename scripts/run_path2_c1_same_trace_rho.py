#!/usr/bin/env python
"""Path-2 C1 hardening: same-trace rho on frozen C2 policies vs LP episodes.

Evaluates each checkpoint on the exact LP episode seeds (base_seed + ep)
with forecast/occupancy noise disabled, matching run_path2_c1_admissibility.py.

Primary admissibility uses wholesale procurement C^w matched to LP(p_t).
Also logs retail C^r, mean alpha/beta, and incentive paid.

Writes results/path2/c1/same_trace_rho.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from path2_common import (  # noqa: E402
    CKPT_DIR,
    DEFAULT_SEEDS_N10,
    PATH2_DIR,
    boot_iqm,
    ensure_dirs,
    parse_seeds,
    read_json,
    rho,
    write_json,
)
from hybrid_dr.algorithms.checkpoints import load_agent  # noqa: E402
from hybrid_dr.training.trainer import _unflatten_actions, build_env, load_config  # noqa: E402
from hybrid_dr.utils.device import print_device_info  # noqa: E402

TRACKS = {
    "suite_e_synthetic": {
        "config": "configs/phase6.yaml",
        "driver": "synthetic",
        "lp_track": "suite_e_synthetic",
    },
    "real_nsw1": {
        "config": "configs/phase6_real_prices.yaml",
        "driver": "real",
        "lp_track": "real_nsw1",
    },
}


def ckpt_path(driver: str, algorithm: str, seed: int) -> Path:
    return CKPT_DIR / f"{driver}__{algorithm}__seed{seed}.pt"


def disable_noise(env) -> None:
    env.config.price_forecast_error = 0.0
    env.config.pv_forecast_error = 0.0
    env.config.occupancy_noise = 0.0


def rollout_episode(agent, algorithm: str, env, ep_seed: int) -> dict:
    obs = env.reset(seed=ep_seed)
    done = False
    while not done:
        if algorithm == "ddpg":
            flat_obs = np.concatenate(obs).astype(np.float32)
            flat_act = agent.select_action(flat_obs, noise_scale=0.0)
            actions = _unflatten_actions(
                flat_act, None, obs, act_dims=list(env.action_dims)
            )
        else:
            actions = agent.select_actions(obs, noise_scale=0.0)
        obs, _, done, _ = env.step(actions)
    return env.episode_summary()


def aggregate_cells(cells: list[dict], phi: float) -> dict:
    rhos = np.array(
        [c["rho_w"] for c in cells if c.get("rho_w") is not None], dtype=float
    )
    costs_w = np.array([c["policy_cost_wholesale"] for c in cells], dtype=float)
    costs_r = np.array([c["policy_cost_retail"] for c in cells], dtype=float)
    served = np.array([c["served_frac_mean"] for c in cells], dtype=float)
    alphas = np.array([c["alpha_mean"] for c in cells], dtype=float)
    betas = np.array([c["beta_mean"] for c in cells], dtype=float)
    incentives = np.array([c["incentive_paid"] for c in cells], dtype=float)
    strict = np.array([c["admissible_strict"] for c in cells], dtype=bool)
    precond = served >= phi - 1e-9
    return {
        "n_cells": len(cells),
        "cost_basis": "wholesale",
        "wholesale_cost_stats": boot_iqm(costs_w) if len(costs_w) else {},
        "retail_cost_stats": boot_iqm(costs_r) if len(costs_r) else {},
        "rho_w_stats": boot_iqm(rhos) if len(rhos) else {},
        # Backward-compatible aliases used by older manuscript tooling:
        "cost_stats": boot_iqm(costs_w) if len(costs_w) else {},
        "rho_stats": boot_iqm(rhos) if len(rhos) else {},
        "alpha_mean": float(np.mean(alphas)) if len(alphas) else None,
        "beta_mean": float(np.mean(betas)) if len(betas) else None,
        "incentive_paid_mean": float(np.mean(incentives)) if len(incentives) else None,
        "served_frac_mean": float(np.mean(served)) if len(served) else None,
        "frac_served_ge_phi": float(np.mean(precond)) if len(precond) else None,
        "frac_admissible_strict": float(np.mean(strict)) if len(strict) else None,
        "frac_admissible_strict_when_served_ok": (
            float(np.mean(strict[precond])) if precond.any() else None
        ),
        "n_strict_fail": int(np.sum(~strict)),
        "n_served_fail": int(np.sum(~precond)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lp-bounds", default="results/path2/c1/lp_bounds.json")
    parser.add_argument("--base-seed", type=int, default=42, help="LP campaign seed")
    parser.add_argument("--episodes", type=int, default=5, help="LP episodes 0..N-1")
    parser.add_argument("--served-frac", type=float, default=0.90)
    parser.add_argument("--seeds", default=DEFAULT_SEEDS_N10, help="Policy checkpoint seeds")
    parser.add_argument("--algorithms", default="attention_maddpg,maddpg,ddpg")
    parser.add_argument(
        "--tracks",
        default="suite_e_synthetic,real_nsw1",
        help="Comma-separated track keys",
    )
    parser.add_argument("--quick", action="store_true", help="1 policy seed, 1 episode")
    args = parser.parse_args()
    ensure_dirs()
    print_device_info()

    lp_bundle = read_json(ROOT / args.lp_bounds)
    algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    track_names = [t.strip() for t in args.tracks.split(",") if t.strip()]
    policy_seeds = parse_seeds(args.seeds)
    n_eps = args.episodes
    if args.quick:
        policy_seeds = policy_seeds[:1]
        n_eps = min(1, n_eps)

    cells: list[dict] = []
    for track_name in track_names:
        meta = TRACKS[track_name]
        cfg = load_config(ROOT / meta["config"])
        lp_track = lp_bundle["tracks"][meta["lp_track"]]
        lp_rows = lp_track["lp_per_episode"]
        if len(lp_rows) < n_eps:
            raise ValueError(
                f"LP track {meta['lp_track']} has {len(lp_rows)} episodes; need {n_eps}"
            )
        for algorithm in algorithms:
            for pseed in policy_seeds:
                path = ckpt_path(meta["driver"], algorithm, pseed)
                if not path.exists():
                    print(f"  MISSING {path.name}; skip")
                    continue
                print(f"=== {track_name} {algorithm} policy_seed={pseed} ===")
                agent = load_agent(
                    path,
                    algorithm=algorithm,
                    train_cfg={
                        **cfg.get("training", {}),
                        "attention_critic": cfg.get("attention_critic", {}),
                    },
                )
                env = build_env(cfg, seed=args.base_seed, dr_mode="hybrid")
                disable_noise(env)
                for ep in range(n_eps):
                    ep_seed = args.base_seed + ep
                    lp_row = lp_rows[ep]
                    lp_cost = lp_row.get("cost") if lp_row.get("success") else None
                    summary = rollout_episode(agent, algorithm, env, ep_seed)
                    cost_r = float(summary.get("retail_cost", summary.get("gross_cost", summary["total_cost"])))
                    cost_w = float(summary.get("wholesale_cost", cost_r))
                    served = float(summary.get("served_frac_mean", 1.0))
                    alpha_mean = float(summary.get("alpha_mean", 1.0))
                    beta_mean = float(summary.get("beta_mean", 0.0))
                    incentive = float(summary.get("incentive_paid", 0.0))
                    r_w = rho(cost_w, lp_cost)
                    r_r = rho(cost_r, lp_cost)  # diagnostic only (mismatched basis)
                    cell = {
                        "track": track_name,
                        "algorithm": algorithm,
                        "policy_seed": pseed,
                        "lp_base_seed": args.base_seed,
                        "episode": ep,
                        "episode_seed": ep_seed,
                        "policy_cost_wholesale": cost_w,
                        "policy_cost_retail": cost_r,
                        "policy_cost": cost_w,  # alias: primary = wholesale
                        "alpha_mean": alpha_mean,
                        "beta_mean": beta_mean,
                        "incentive_paid": incentive,
                        "served_frac_mean": served,
                        "lp_cost": lp_cost,
                        "rho_w": r_w,
                        "rho_retail_mismatched": r_r,
                        "rho": r_w,
                        "admissible_strict": (
                            None
                            if lp_cost is None
                            else bool(cost_w >= float(lp_cost) - 1e-6)
                        ),
                        "served_ge_phi": bool(served >= args.served_frac - 1e-9),
                        "checkpoint": path.name,
                    }
                    cells.append(cell)
                    print(
                        f"  ep{ep}: Cw={cost_w:.3f} Cr={cost_r:.3f} "
                        f"alpha={alpha_mean:.3f} lp={lp_cost} rho_w={r_w} "
                        f"strict={cell['admissible_strict']} served={served:.4f}"
                    )

    aggregates: dict = {}
    for track_name in track_names:
        for algorithm in algorithms:
            subset = [
                c
                for c in cells
                if c["track"] == track_name and c["algorithm"] == algorithm
            ]
            if not subset:
                continue
            key = f"{track_name}__{algorithm}"
            aggregates[key] = aggregate_cells(subset, args.served_frac)
            # Seed-42-only slice (policy trained at LP base seed).
            s42 = [c for c in subset if c["policy_seed"] == args.base_seed]
            if s42:
                aggregates[key]["seed42_policy_only"] = aggregate_cells(
                    s42, args.served_frac
                )

    out = {
        "study": "path2_c1_same_trace_rho",
        "lp_bounds": str((ROOT / args.lp_bounds).as_posix()),
        "base_seed": args.base_seed,
        "episodes": n_eps,
        "served_frac_floor": args.served_frac,
        "policy_seeds": policy_seeds,
        "algorithms": algorithms,
        "tracks": track_names,
        "quick": bool(args.quick),
        "cost_basis_primary": "wholesale",
        "protocol": (
            "Frozen C2 checkpoints rolled out on LP episode seeds "
            f"(reset seed = {args.base_seed}+ep) with forecast/occupancy noise=0; "
            "rho_w = wholesale_cost / lp_per_episode[ep].cost (matched to LP p_t); "
            "retail_cost and alpha/beta logged separately; "
            "admissible_strict iff wholesale_cost >= LP."
        ),
        "cells": cells,
        "aggregates": aggregates,
    }
    out_path = PATH2_DIR / "c1" / (
        "same_trace_rho_quick.json" if args.quick else "same_trace_rho.json"
    )
    write_json(out_path, out)
    print("Wrote", out_path)
    print("Same-trace rho (wholesale) complete.")


if __name__ == "__main__":
    main()
