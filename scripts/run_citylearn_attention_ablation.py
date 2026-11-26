#!/usr/bin/env python
"""CityLearn attention on/off ablation (one seed).

Compares Attention-MADDPG vs MADDPG under identical CityLearn reward/config.
Does not re-run DDPG. Saves to results/citylearn_attention_ablation.json.

Run in .venv-citylearn:
  python scripts/run_citylearn_attention_ablation.py
  python scripts/run_citylearn_attention_ablation.py --quick
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_citylearn_experiment import (  # noqa: E402
    build_citylearn_env,
    evaluate_citylearn_with_native_kpis,
)
from hybrid_dr.env.citylearn_env import CITYLEARN_AVAILABLE
from hybrid_dr.training.trainer import load_config, save_results, train_rl
from hybrid_dr.utils.device import print_device_info


def main() -> None:
    parser = argparse.ArgumentParser(description="CityLearn attention on/off ablation")
    parser.add_argument("--config", default="configs/citylearn.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    config_path = ROOT / args.config
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    config = load_config(config_path)
    if args.quick:
        config.setdefault("training", {})["total_episodes"] = 15
        config.setdefault("training", {})["warmup_steps"] = 200
        config.setdefault("training", {})["eval_interval"] = 5

    episodes = config.get("training", {}).get("total_episodes", 200)
    # Attention on vs attention off (plain MADDPG), same env/reward.
    variants = [
        ("with_attention", "attention_maddpg"),
        ("without_attention", "maddpg"),
    ]

    import hybrid_dr.training.trainer as trainer_mod

    original_build = trainer_mod.build_env
    trainer_mod.build_env = lambda cfg, seed, dr_mode=None, backend=None: build_citylearn_env(
        cfg, seed, dr_mode or "hybrid"
    )

    out_dir = ROOT / config.get("experiment", {}).get("output_dir", "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "citylearn_attention_ablation.json"

    print("=== Device ===", flush=True)
    device_info = print_device_info()
    backend_name = "citylearn_v2" if CITYLEARN_AVAILABLE else "citylearn_compat"
    results = {
        "benchmark": backend_name,
        "ablation": "attention_on_off",
        "schema": config.get("citylearn", {}).get(
            "schema", "citylearn_challenge_2023_phase_2_local_evaluation"
        ),
        "seed": args.seed,
        "training_episodes_per_run": episodes,
        "device": {
            "cuda_available": device_info.cuda_available,
            "device_name": device_info.device_name,
        },
        "variants": {},
    }

    total = len(variants)
    print(
        f"\n=== CityLearn attention ablation: {total} runs x {episodes} episodes "
        f"| seed={args.seed} | backend={backend_name} ===\n",
        flush=True,
    )

    try:
        for idx, (key, algo) in enumerate(variants, start=1):
            label = f"CityLearn {key}"
            print(f">>> Run {idx}/{total} ({100.0 * idx / total:.0f}%): {label}", flush=True)
            agent, history = train_rl(
                algo,
                config,
                seed=args.seed,
                run_label=label,
                show_progress=True,
            )
            print(f">>> Evaluating: {label}", flush=True)
            metrics = evaluate_citylearn_with_native_kpis(agent, algo, config, seed=args.seed)
            metrics["algorithm"] = algo
            metrics["training_history"] = history
            results["variants"][key] = metrics
            native = metrics.get("native_citylearn_kpis", {})
            print(
                f">>> Done {key} | cost: {metrics['total_cost']:.2f} | "
                f"peak: {metrics['peak_demand_kw']:.2f} kW | "
                f"PAR: {metrics['par']:.2f} | "
                f"self_suff: {metrics.get('self_sufficiency_mean', 0):.3f}",
                flush=True,
            )
            if native:
                print(
                    f">>> Native KPIs {key} | cost_total: {native.get('cost_total', float('nan')):.3f} | "
                    f"elec: {native.get('electricity_consumption_total', float('nan')):.3f} | "
                    f"daily_peak: {native.get('daily_peak_average', float('nan')):.3f}",
                    flush=True,
                )
            print(
                f">>> Overall progress: {idx}/{total} runs complete "
                f"({100.0 * idx / total:.0f}%)\n",
                flush=True,
            )
    finally:
        trainer_mod.build_env = original_build

    save_results(results, out_path)
    print(f"=== Attention ablation complete ===", flush=True)
    print(f"Saved to {out_path}", flush=True)
    for key, metrics in results["variants"].items():
        print(
            f"  {key}: cost={metrics['total_cost']:.2f} | "
            f"peak={metrics['peak_demand_kw']:.2f} kW | PAR={metrics['par']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
