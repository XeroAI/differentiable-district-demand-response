#!/usr/bin/env python
"""Path-2 C1: LP-bound admissibility (rho) + accounting invariant probes.

Does not overwrite phase5_perfect_foresight.json.
Writes results/path2/c1/*.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from path2_common import PATH2_DIR, ensure_dirs, read_json, rho, write_json  # noqa: E402
from run_phase5_perfect_foresight import solve_lp, uncontrolled_cost  # noqa: E402
from hybrid_dr.training.trainer import build_env, load_config  # noqa: E402


def run_lp_campaign(config_path: Path, seed: int, episodes: int, served_frac: float) -> dict:
    config = load_config(config_path)
    env = build_env(config, seed=seed, dr_mode="hybrid", fix_alpha=1.0)
    lp_rows = []
    unc_rows = []
    for ep in range(episodes):
        env.config.price_forecast_error = 0.0
        env.config.pv_forecast_error = 0.0
        env.config.occupancy_noise = 0.0
        env.reset(seed=seed + ep)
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
        lp = solve_lp(trace, served_frac=served_frac)
        unc_rows.append(unc)
        lp_rows.append(lp)
        print(
            f"  [{config_path.name}] ep {ep}: unc={unc['cost']:.2f} "
            f"LP={lp.get('cost')} ok={lp.get('success')}"
        )

    lp_costs = [r["cost"] for r in lp_rows if r.get("success") and r["cost"] is not None]
    return {
        "config": str(config_path.as_posix()),
        "seed": seed,
        "episodes": episodes,
        "served_frac_floor": served_frac,
        "physics_version": config.get("environment", {}).get("physics_version"),
        "price_source_note": config.get("data", {}),
        "uncontrolled_mean_cost": float(np.mean([r["cost"] for r in unc_rows])),
        "lp_mean_cost": float(np.mean(lp_costs)) if lp_costs else None,
        "lp_per_episode": lp_rows,
        "uncontrolled_per_episode": unc_rows,
    }


def attach_rho_table(lp_mean: float | None, methods: dict[str, float], tag: str) -> dict:
    rows = {}
    for name, cost in methods.items():
        r = rho(cost, lp_mean)
        rows[name] = {
            "cost": cost,
            "lp_mean_cost": lp_mean,
            "rho": r,
            # Strict: same-trace proposition. Soft: unmatched-episode tolerance (paper uses ~0.95).
            "admissible_strict": None if lp_mean is None else bool(cost >= lp_mean - 1e-6),
            "admissible_soft": None if r is None else bool(r >= 0.95),
            "track": tag,
        }
    return rows


def extract_method_costs(blob: dict, key_path: list[str] | None = None) -> dict[str, float]:
    """Pull total_cost from nested frozen result dicts."""
    node = blob
    if key_path:
        for k in key_path:
            node = node[k]
    out = {}
    if "methods" in node:
        node = node["methods"]
    if "main" in node and isinstance(node["main"], dict):
        node = node["main"]
    for name, row in node.items():
        if isinstance(row, dict) and "total_cost" in row:
            out[name] = float(row["total_cost"])
    return out


def probe_invariants(seed: int = 42) -> dict:
    """I1–I3 probes: legacy vs phase6 physics with controlled actions."""
    results = {}
    for tag, cfg_path in [
        ("legacy", ROOT / "configs" / "default.yaml"),
        ("phase6", ROOT / "configs" / "phase6.yaml"),
    ]:
        config = load_config(cfg_path)
        env = build_env(config, seed=seed, dr_mode="hybrid", fix_alpha=1.0)
        env.config.price_forecast_error = 0.0
        env.config.pv_forecast_error = 0.0
        env.config.occupancy_noise = 0.0
        env.reset(seed=seed)
        n = env.config.num_households

        # I2: charge-only should raise G relative to zero-ESS on same endowments.
        # Snapshot endowments by resetting once, then two rollouts need same start —
        # use successive resets with same seed and identical zero vs charge actions.
        def rollout(charge: bool) -> float:
            env.reset(seed=seed)
            G = 0.0
            for _ in range(env.config.episode_steps):
                actions = [np.zeros(2, dtype=np.float32) for _ in range(n + 1)]
                actions[0] = np.array([0.0, -1.0], dtype=np.float32)
                if charge:
                    for i in range(1, n + 1):
                        actions[i] = np.array([1.0, 0.0], dtype=np.float32)  # max charge
                _, _, done, info = env.step(actions)
                G += float(info["district_import"])
                if done:
                    break
            return G

        g0 = rollout(False)
        g_charge = rollout(True)

        # I1/I3: flex-curtail heavy then check served vs deferred residual under phase6.
        env.reset(seed=seed)
        for _ in range(env.config.episode_steps):
            actions = [np.zeros(2, dtype=np.float32) for _ in range(n + 1)]
            actions[0] = np.array([0.0, -1.0], dtype=np.float32)
            for i in range(1, n + 1):
                actions[i] = np.array([0.0, 1.0], dtype=np.float32)  # max flex reduce
            _, _, done, _ = env.step(actions)
            if done:
                break
        summary = env.episode_summary()
        results[tag] = {
            "config": str(cfg_path.as_posix()),
            "physics_version": config.get("environment", {}).get("physics_version", "legacy"),
            "I2_G_zero_ess": g0,
            "I2_G_charge_only": g_charge,
            "I2_charge_raises_import": bool(g_charge > g0 + 1e-3),
            "I3_served_frac_mean": summary.get("served_frac_mean"),
            "I3_cost_per_served": summary.get("cost_per_served"),
            "I1_flex_deferred_end": summary.get("energy_flex_deferred_end"),
            "I1_energy_flex_reduced": summary.get("energy_flex_reduced"),
            "gross_cost": summary.get("gross_cost"),
        }
    # Cross-check: Suite A Attention cost vs phase5 LP (legacy admissibility fail).
    phase5 = read_json(ROOT / "results" / "phase5_perfect_foresight.json")
    suite_a = read_json(ROOT / "results" / "main_results.json")
    lp_a = phase5.get("lp_mean_cost")
    attn_a = float(suite_a["methods"]["attention_maddpg"]["total_cost"])
    results["legacy_suite_a_attention_vs_lp"] = {
        "attention_cost": attn_a,
        "lp_mean_cost": lp_a,
        "rho": rho(attn_a, lp_a),
        "admissible": bool(attn_a >= lp_a - 1e-6) if lp_a else None,
        "note": "rho << 1 indicates inadmissible under-service / accounting defect",
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--served-frac", type=float, default=0.90)
    parser.add_argument("--skip-lp", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    out_dir = PATH2_DIR / "c1"

    print("=== C1 invariant probes ===")
    inv = probe_invariants(seed=args.seed)
    write_json(out_dir / "invariants_probe.json", inv)
    print("Wrote", out_dir / "invariants_probe.json")

    lp_bundle_path = out_dir / "lp_bounds.json"
    if args.skip_lp and lp_bundle_path.exists():
        lp_bundle = read_json(lp_bundle_path)
        print("Reusing existing", lp_bundle_path)
    else:
        lp_bundle = {"seed": args.seed, "episodes": args.episodes, "tracks": {}}
        for name, cfg in [
            ("legacy_default", ROOT / "configs" / "default.yaml"),
            ("suite_e_synthetic", ROOT / "configs" / "phase6.yaml"),
            ("real_nsw1", ROOT / "configs" / "phase6_real_prices.yaml"),
        ]:
            print(f"=== C1 LP campaign: {name} ===")
            lp_bundle["tracks"][name] = run_lp_campaign(
                cfg, seed=args.seed, episodes=args.episodes, served_frac=args.served_frac
            )
        write_json(lp_bundle_path, lp_bundle)
        print("Wrote", lp_bundle_path)

    # Attach rho to frozen method tables.
    suite_e = read_json(ROOT / "results" / "phase6_suite_e.json")
    real = read_json(ROOT / "results" / "phase10_suite_e_real_prices.json")
    main_a = read_json(ROOT / "results" / "main_results.json")
    phase5 = read_json(ROOT / "results" / "phase5_perfect_foresight.json")

    lp_e = lp_bundle["tracks"].get("suite_e_synthetic", {}).get("lp_mean_cost")
    lp_r = lp_bundle["tracks"].get("real_nsw1", {}).get("lp_mean_cost")
    lp_leg = lp_bundle["tracks"].get("legacy_default", {}).get("lp_mean_cost") or phase5.get(
        "lp_mean_cost"
    )

    rho_tables = {
        "suite_e_synthetic": attach_rho_table(lp_e, extract_method_costs(suite_e, ["main"]), "suite_e"),
        "real_nsw1": attach_rho_table(
            lp_r, extract_method_costs(real.get("main", real), None), "real_nsw1"
        ),
        "legacy_suite_a": attach_rho_table(
            lp_leg, extract_method_costs(main_a), "legacy_suite_a"
        ),
        "lp_means": {
            "suite_e_synthetic": lp_e,
            "real_nsw1": lp_r,
            "legacy_default_or_phase5": lp_leg,
        },
    }

    # MPC online foil vs LP (synthetic).
    mpc_path = ROOT / "results" / "phase10_mpc_ablation.json"
    if mpc_path.exists() and lp_e is not None:
        mpc = read_json(mpc_path)
        methods = mpc.get("methods", mpc)
        mpc_rho = {}
        for k, v in methods.items():
            if isinstance(v, dict) and "total_cost" in v:
                mpc_rho[k] = {
                    "cost": float(v["total_cost"]),
                    "rho": rho(float(v["total_cost"]), lp_e),
                    "admissible": bool(float(v["total_cost"]) >= lp_e - 1e-6),
                }
        rho_tables["mpc_ablation_vs_suite_e_lp"] = mpc_rho

    write_json(out_dir / "rho_tables.json", rho_tables)
    if not args.skip_lp:
        pass  # lp_bounds already written above
    print("Wrote", out_dir / "rho_tables.json")
    print("C1 complete.")


if __name__ == "__main__":
    main()
