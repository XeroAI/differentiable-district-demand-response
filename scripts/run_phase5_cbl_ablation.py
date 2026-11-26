#!/usr/bin/env python
"""Phase 5 M4: Suite B DR-mode ablation under fixed customer baseline (CBL).

Trains Attention-MADDPG for price_only / incentive_only / hybrid with
incentive_ref=fixed_cbl and compares to frozen Suite B running-peak results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.training.trainer import (  # noqa: E402
    evaluate_agent,
    load_config,
    train_rl,
)
from hybrid_dr.utils.device import print_device_info  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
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

    print_device_info()
    modes = ["price_only", "incentive_only", "hybrid"]
    results = {
        "phase": 5,
        "item": "M4",
        "incentive_ref": "fixed_cbl",
        "seed": args.seed,
        "episodes": config.get("training", {}).get("total_episodes", 200),
        "modes": {},
    }

    frozen = json.loads((ROOT / "results" / "ablation_results.json").read_text(encoding="utf-8"))
    running = {
        "price_only": frozen.get("dr_mode_price_only", {}),
        "incentive_only": frozen.get("dr_mode_incentive_only", {}),
        "hybrid": frozen.get("dr_mode_hybrid", {}),
    }

    for i, mode in enumerate(modes, 1):
        label = f"CBL Attention {mode}"
        print(f"\n=== [{i}/{len(modes)}] {label} ===")
        agent, history = train_rl(
            "attention_maddpg",
            config,
            seed=args.seed,
            dr_mode=mode,
            incentive_ref="fixed_cbl",
            run_label=label,
            show_progress=True,
        )
        metrics = evaluate_agent(
            agent,
            "attention_maddpg",
            config,
            seed=args.seed,
            dr_mode=mode,
            incentive_ref="fixed_cbl",
        )
        metrics["training_history"] = history
        base = running.get(mode, {})
        results["modes"][mode] = {
            "fixed_cbl": {
                "total_cost": metrics.get("total_cost"),
                "peak_demand_kw": metrics.get("peak_demand_kw"),
                "incentive_paid": metrics.get("incentive_paid"),
                "gross_cost": metrics.get("gross_cost", metrics.get("total_cost")),
                "energy_grid_import": metrics.get("energy_grid_import"),
            },
            "running_peak_suite_b": {
                "total_cost": base.get("total_cost"),
                "peak_demand_kw": base.get("peak_demand_kw"),
                "incentive_paid": base.get("incentive_paid"),
            },
            "training_history": history,
        }
        print(
            f"Done {mode}: CBL cost={metrics.get('total_cost'):.2f} "
            f"(Suite B running-peak was {base.get('total_cost')})"
        )

    # Mechanism survival check
    costs = {m: results["modes"][m]["fixed_cbl"]["total_cost"] for m in modes}
    results["hybrid_still_best"] = costs["hybrid"] == min(costs.values())
    results["note"] = (
        "Fixed CBL = sum(base_load+flex_load) at reset. Suite B running-peak numbers "
        "are frozen ablations and are not re-run here."
    )

    path = ROOT / "results" / "phase5_cbl_ablation.json"
    # Strip bulky history duplicate if needed — keep for checkpoint protocol
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Wrote", path)
    print("hybrid_still_best:", results["hybrid_still_best"], costs)


if __name__ == "__main__":
    main()
