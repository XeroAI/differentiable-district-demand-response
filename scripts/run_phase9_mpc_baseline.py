#!/usr/bin/env python
"""Phase 9: evaluate short-horizon MPC (+ legacy heuristic) under Phase 6 physics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.training.trainer import evaluate_baseline, load_config  # noqa: E402
from hybrid_dr.utils.device import print_device_info  # noqa: E402


def main() -> None:
    print_device_info()
    config = load_config(ROOT / "configs/phase6.yaml")
    seed = 42
    methods = ["rbc", "adaptive_mpc", "short_horizon_mpc", "forecast_only"]
    out = {
        "phase": 9,
        "item": "tier_b_mpc",
        "config": "configs/phase6.yaml",
        "seed": seed,
        "physics_version": config.get("environment", {}).get("physics_version"),
        "methods": {},
        "note": (
            "short_horizon_mpc = receding LP (H=6). adaptive_mpc = myopic heuristic. "
            "Compare to Suite E RL rows in phase6_suite_e.json; do not overwrite Suite E."
        ),
    }
    suite_e = {}
    se_path = ROOT / "results" / "phase6_suite_e.json"
    if se_path.exists():
        suite_e = json.loads(se_path.read_text(encoding="utf-8")).get("main", {})

    for name in methods:
        print(f"\n=== {name} ===")
        metrics = evaluate_baseline(name, config, seed=seed)
        out["methods"][name] = {
            k: metrics[k]
            for k in [
                "total_cost",
                "cost_per_served",
                "peak_demand_kw",
                "energy_grid_import",
                "served_frac_mean",
                "incentive_paid",
                "par",
                "self_sufficiency_mean",
            ]
            if k in metrics
        }
        print(
            f"{name}: cost={out['methods'][name]['total_cost']:.2f} "
            f"cps={out['methods'][name].get('cost_per_served', float('nan')):.4f} "
            f"served={out['methods'][name].get('served_frac_mean', float('nan')):.3f}"
        )

    # Attach Suite E RL reference costs for manuscript table
    out["suite_e_reference"] = {}
    for m in ["attention_maddpg", "maddpg", "ddpg", "rbc", "adaptive_mpc"]:
        if m in suite_e:
            out["suite_e_reference"][m] = {
                "total_cost": suite_e[m].get("total_cost"),
                "cost_per_served": suite_e[m].get("cost_per_served"),
                "served_frac_mean": suite_e[m].get("served_frac_mean"),
            }

    path = ROOT / "results" / "phase9_mpc_baseline.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", path)


if __name__ == "__main__":
    main()
