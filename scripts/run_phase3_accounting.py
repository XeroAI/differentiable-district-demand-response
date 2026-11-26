#!/usr/bin/env python
"""Phase 3 accounting suite: energy balance, gross/net cost, alpha/beta, alpha-pinned DR.

Saves results/phase3_accounting.json without overwriting frozen Suite A/B JSON.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.training.trainer import (
    evaluate_agent,
    evaluate_baseline,
    load_config,
    save_results,
    train_rl,
)
from hybrid_dr.utils.device import print_device_info


def _pick(m: dict, keys: list[str]) -> dict:
    return {k: m[k] for k in keys if k in m}


AUDIT_KEYS = [
    "total_cost",
    "gross_cost",
    "incentive_paid",
    "net_cost_consumer",
    "net_cost_system",
    "peak_demand_kw",
    "mean_demand_kw",
    "par",
    "comfort_violation_total",
    "self_sufficiency_mean",
    "energy_grid_import",
    "energy_grid_export",
    "energy_load_served",
    "energy_load_unconstrained",
    "energy_flex_reduced",
    "energy_pv_gen",
    "energy_pv_self",
    "energy_pv_curtailed",
    "cost_per_served",
    "alpha_mean",
    "alpha_std",
    "alpha_frac_at_low",
    "alpha_frac_at_high",
    "beta_mean",
    "beta_std",
    "beta_frac_at_high",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 accounting experiments")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    if args.episodes:
        config.setdefault("training", {})["total_episodes"] = args.episodes
    if args.quick:
        config.setdefault("training", {})["total_episodes"] = 15
        config.setdefault("training", {})["warmup_steps"] = 200
        config.setdefault("training", {})["eval_interval"] = 5

    episodes = config.get("training", {}).get("total_episodes", 200)
    out_dir = ROOT / config.get("experiment", {}).get("output_dir", "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Device ===")
    device_info = print_device_info()
    results: dict = {
        "phase": 3,
        "config": str(args.config),
        "seed": args.seed,
        "training_episodes": episodes,
        "accounting_notes": {
            "gross_cost": "procurement under effective price (same as historical total_cost)",
            "net_cost_consumer": "gross_cost - incentive_paid (rebate interpretation)",
            "net_cost_system": "gross_cost + incentive_paid (aggregator funds incentives)",
            "energy_units": "kW·step sums as implemented (no separate Δt factor)",
            "fix_alpha": "when set to 1.0, price multiplier pinned; incentive still free",
        },
        "device": {
            "cuda_available": device_info.cuda_available,
            "device_name": device_info.device_name,
            "note": device_info.note,
        },
        "baselines": {},
        "dr_modes": {},
        "alpha_pinned": {},
    }

    print("=== Baselines (instrumented eval) ===")
    for name in ["rbc", "adaptive_mpc", "forecast_only"]:
        print(f"Evaluating {name}...")
        m = evaluate_baseline(name, config, seed=args.seed, dr_mode="hybrid")
        results["baselines"][name] = _pick(m, AUDIT_KEYS + [f"{k}_std" for k in AUDIT_KEYS])

    # DR-mode suite + alpha-pinned hybrid (Attention-MADDPG)
    runs = [
        ("price_only", "price_only", None),
        ("incentive_only", "incentive_only", None),
        ("hybrid", "hybrid", None),
        ("hybrid_alpha_pinned", "hybrid", 1.0),
    ]
    total = len(runs)
    for i, (key, mode, fix_a) in enumerate(runs, start=1):
        label = f"Attention-MADDPG {key}"
        print(f"\n=== [{i}/{total}] Training {label} | episodes={episodes} ===")
        agent, history = train_rl(
            "attention_maddpg",
            config,
            seed=args.seed,
            dr_mode=mode,
            fix_alpha=fix_a,
            run_label=label,
            show_progress=True,
        )
        print(f"Evaluating {label}...")
        metrics = evaluate_agent(
            agent,
            "attention_maddpg",
            config,
            seed=args.seed,
            dr_mode=mode,
            fix_alpha=fix_a,
        )
        row = _pick(metrics, AUDIT_KEYS + [f"{k}_std" for k in AUDIT_KEYS])
        row["training_history"] = history
        row["dr_mode"] = mode
        row["fix_alpha"] = fix_a
        if key == "hybrid_alpha_pinned":
            results["alpha_pinned"][key] = row
        else:
            results["dr_modes"][key] = row
        print(
            f"Done {key} | gross={row.get('gross_cost', row.get('total_cost')):.3f} | "
            f"incentive={row.get('incentive_paid', 0):.4f} | "
            f"served={row.get('energy_load_served', 0):.1f} | "
            f"flex_red={row.get('energy_flex_reduced', 0):.1f} | "
            f"alpha_mean={row.get('alpha_mean', 0):.3f}"
        )
        # Checkpoint partial results after each run
        save_results(results, out_dir / "phase3_accounting.json")

    save_results(results, out_dir / "phase3_accounting.json")
    print(f"\nSaved {out_dir / 'phase3_accounting.json'}")


if __name__ == "__main__":
    main()
