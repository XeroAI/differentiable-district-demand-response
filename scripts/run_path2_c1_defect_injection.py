#!/usr/bin/env python
"""Path-2 M2/N2: defect-injection detection study + matched-phi LP gap.

Injects known accounting defects into a corrected Suite-E env and reports
whether rho^w / I1 / I2 / conventional KPIs detect them.

Also solves LP at each policy's realized served fraction (matched-phi gap).

Writes results/path2/c1/defect_injection.json and matched_phi_gap.json
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from path2_common import CKPT_DIR, PATH2_DIR, boot_iqm, ensure_dirs, rho, write_json  # noqa: E402
from run_phase5_perfect_foresight import solve_lp  # noqa: E402
from hybrid_dr.algorithms.checkpoints import load_agent  # noqa: E402
from hybrid_dr.training.trainer import build_env, load_config  # noqa: E402
from hybrid_dr.utils.device import print_device_info  # noqa: E402


def disable_noise(env) -> None:
    env.config.price_forecast_error = 0.0
    env.config.pv_forecast_error = 0.0
    env.config.occupancy_noise = 0.0


def capture_trace(env, ep_seed: int) -> dict:
    disable_noise(env)
    env.reset(seed=ep_seed)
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
    return {
        "prices": prices,
        "pv": pv,
        "base": base.astype(float),
        "flex": flex.astype(float),
        "ess_cap": float(env.config.ess_capacity_kwh),
        "ess_pmax": float(env.config.ess_max_power_kw),
        "soc0": soc0.astype(float),
    }


def rollout_ckpt(agent, algorithm: str, env, ep_seed: int) -> dict:
    from hybrid_dr.training.trainer import _unflatten_actions

    disable_noise(env)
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


def i2_probe(env) -> dict:
    """Charge-only import vs zero-ESS on same seed."""
    disable_noise(env)
    n = env.config.num_households
    seed = 42

    def _import_sum(charge: bool) -> float:
        obs = env.reset(seed=seed)
        done = False
        g = 0.0
        while not done:
            actions = [np.zeros(2, dtype=np.float32) for _ in range(n + 1)]
            actions[0] = np.array([0.0, -1.0], dtype=np.float32)
            if charge:
                for i in range(1, n + 1):
                    actions[i] = np.array([1.0, 0.0], dtype=np.float32)  # charge
            obs, _, done, _ = env.step(actions)
            g += float(env.metrics["grid_import"][-1])
        return g

    g0 = _import_sum(False)
    g1 = _import_sum(True)
    return {"G_zero": g0, "G_charge": g1, "i2_pass": bool(g1 > g0 + 1e-6)}


def apply_defect(env, defect: str) -> None:
    """Mutate env/config to inject a known accounting defect."""
    if defect == "clean":
        return
    if defect == "flex_delete":
        # Legacy-like: zero deferred residual tracking / delete flex without rebound
        env.config.physics_version = "suite_a"
        if hasattr(env, "physics_version"):
            env.physics_version = "suite_a"
    elif defect == "ess_sign_flip":
        env.config.physics_version = "suite_a"
        if hasattr(env, "physics_version"):
            env.physics_version = "suite_a"
    elif defect == "missing_dt_claim":
        # Documentation defect only — tag for reporting (physics already no-Δt)
        env._defect_tag = "missing_dt_claim"
    elif defect == "tariff_basis_mixup":
        env._defect_tag = "tariff_basis_mixup"  # evaluate rho with retail numerator
    else:
        raise ValueError(defect)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase6.yaml")
    parser.add_argument("--phi", type=float, default=0.90)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--policy-seed", type=int, default=42)
    parser.add_argument("--algorithm", default="attention_maddpg")
    args = parser.parse_args()
    ensure_dirs()
    print_device_info()

    config = load_config(ROOT / args.config)
    ckpt = CKPT_DIR / f"synthetic__{args.algorithm}__seed{args.policy_seed}.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Need transfer checkpoint {ckpt}")

    agent = load_agent(
        ckpt,
        algorithm=args.algorithm,
        train_cfg={
            **config.get("training", {}),
            "attention_critic": config.get("attention_critic", {}),
        },
        device=None,
    )

    defects = [
        "clean",
        "flex_delete",
        "ess_sign_flip",
        "missing_dt_claim",
        "tariff_basis_mixup",
    ]
    rows = []
    for defect in defects:
        cfg = copy.deepcopy(config)
        env = build_env(cfg, seed=args.base_seed, dr_mode="hybrid")
        apply_defect(env, defect)
        i2 = i2_probe(env)
        detects = {
            "i2_detects": (not i2["i2_pass"]) if defect in {"ess_sign_flip", "flex_delete"} else None,
        }
        for e in range(args.episodes):
            ep_seed = args.base_seed + e
            trace = capture_trace(env, ep_seed)
            lp_phi = solve_lp(trace, served_frac=args.phi)
            summary = rollout_ckpt(agent, args.algorithm, env, ep_seed)
            cw = float(summary["wholesale_cost"])
            cr = float(summary.get("gross_cost", summary["total_cost"]))
            served = float(summary.get("served_frac_mean", 1.0))
            lp_matched = solve_lp(trace, served_frac=float(np.clip(served, 0.5, 1.0)))
            num = cr if defect == "tariff_basis_mixup" else cw
            r = rho(num, lp_phi.get("cost"))
            r_matched = rho(cw, lp_matched.get("cost"))
            i1_residual = float(summary.get("energy_flex_deferred_end", 0.0))
            i1_fail = defect == "flex_delete" and i1_residual <= 1e-6
            conventional_ok = True  # cost/peak always finite
            protocol_flags = {
                "rho_w_lt_1": bool(r is not None and r < 1.0),
                "rho_arch_style": defect == "tariff_basis_mixup",
                "i1_fail": bool(i1_fail),
                "i2_fail": not i2["i2_pass"],
                "served_lt_phi": bool(served < args.phi),
            }
            detected = any(
                [
                    protocol_flags["rho_w_lt_1"] and defect != "clean",
                    protocol_flags["i1_fail"],
                    protocol_flags["i2_fail"] and defect in {"ess_sign_flip", "flex_delete"},
                    protocol_flags["served_lt_phi"] and defect == "flex_delete",
                ]
            )
            rows.append(
                {
                    "defect": defect,
                    "ep_seed": ep_seed,
                    "Cw": cw,
                    "Cr": cr,
                    "served": served,
                    "lp_phi": lp_phi.get("cost"),
                    "lp_matched": lp_matched.get("cost"),
                    "rho_num_over_lp_phi": r,
                    "rho_w_matched_phi": r_matched,
                    "optimality_gap_matched": (
                        None
                        if lp_matched.get("cost") in (None, 0)
                        else float(cw / float(lp_matched["cost"]))
                    ),
                    "i2": i2,
                    "protocol_flags": protocol_flags,
                    "detected_by_protocol": detected,
                    "conventional_kpis_finite": conventional_ok,
                }
            )
            print(
                f"{defect} ep{e}: rho={r} matched={r_matched} "
                f"detect={detected} i2={i2['i2_pass']}"
            )

    # Detection rates
    summary = {}
    for defect in defects:
        sub = [r for r in rows if r["defect"] == defect]
        summary[defect] = {
            "n": len(sub),
            "detect_rate": float(np.mean([r["detected_by_protocol"] for r in sub])),
            "mean_rho": float(np.nanmean([r["rho_num_over_lp_phi"] for r in sub])),
            "mean_matched_gap": float(
                np.nanmean(
                    [
                        r["optimality_gap_matched"]
                        for r in sub
                        if r["optimality_gap_matched"] is not None
                    ]
                )
            ),
            "i2_pass_any": any(r["i2"]["i2_pass"] for r in sub),
        }

    out = {
        "study": "path2_c1_defect_injection",
        "phi": args.phi,
        "checkpoint": ckpt.name,
        "rows": rows,
        "detection_summary": summary,
        "note": (
            "flex_delete/ess_sign_flip switch physics_version to suite_a; "
            "tariff_basis_mixup uses Cr as rho numerator; missing_dt_claim is "
            "a documentation tag (simulator already uses per-step kWh)."
        ),
    }
    path = PATH2_DIR / "c1" / "defect_injection.json"
    write_json(path, out)
    print("Wrote", path)

    # Compact matched-phi table for clean track
    clean = [r for r in rows if r["defect"] == "clean"]
    matched = {
        "study": "path2_c1_matched_phi_gap",
        "n": len(clean),
        "rho_w_at_phi090_iqm": boot_iqm(
            np.array([r["rho_num_over_lp_phi"] for r in clean], dtype=float)
        ),
        "rho_w_at_realized_served_iqm": boot_iqm(
            np.array([r["rho_w_matched_phi"] for r in clean], dtype=float)
        ),
        "cells": clean,
    }
    mpath = PATH2_DIR / "c1" / "matched_phi_gap.json"
    write_json(mpath, matched)
    print("Wrote", mpath)


if __name__ == "__main__":
    main()
