#!/usr/bin/env python
"""Robustness and ablation experiments."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.training.trainer import (
    evaluate_agent,
    load_config,
    save_results,
    train_rl,
)
from hybrid_dr.utils.device import print_device_info


def _train_and_eval(
    *,
    label: str,
    run_index: int,
    total_runs: int,
    algorithm: str,
    config: dict,
    seed: int,
    dr_mode: str = "hybrid",
    results_key: str,
    results_bucket: dict,
) -> None:
    print(f"\n>>> Run {run_index}/{total_runs}: {label}")
    agent, history = train_rl(
        algorithm,
        config,
        seed=seed,
        dr_mode=dr_mode,
        run_label=label,
        show_progress=True,
    )
    print(f">>> Evaluating: {label}")
    metrics = evaluate_agent(agent, algorithm, config, seed=seed, dr_mode=dr_mode)
    metrics["training_history"] = history
    results_bucket[results_key] = metrics
    print(
        f">>> Done {label} | cost: {metrics['total_cost']:.2f} | "
        f"peak: {metrics['peak_demand_kw']:.2f} kW | "
        f"PAR: {metrics['par']:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid DR ablations and robustness")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    if args.quick:
        config.setdefault("training", {})["total_episodes"] = 15
        config.setdefault("training", {})["warmup_steps"] = 200
        config.setdefault("training", {})["eval_interval"] = 5

    episodes = config.get("training", {}).get("total_episodes", 200)
    seeds = config.get("robustness", {}).get("seeds", [11, 22, 33, 44, 55])
    stress_cfg = config.get("robustness", {}).get("stress_tests", [])
    if args.quick:
        seeds = seeds[:2]
        stress_cfg = stress_cfg[:1]

    # Count total training runs for overall progress
    total_runs = 3 + 2 + 2 + len(seeds) + len(stress_cfg)
    run_idx = 0

    out_dir = ROOT / config.get("experiment", {}).get("output_dir", "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Device ===")
    device_info = print_device_info()
    results = {
        "device": {
            "pytorch": __import__("torch").__version__,
            "cuda_available": device_info.cuda_available,
            "device_name": device_info.device_name,
            "note": device_info.note,
        },
        "training_episodes_per_run": episodes,
        "ablations": {},
        "robustness": {},
    }

    print(f"\n=== Ablations plan: {total_runs} training runs x {episodes} episodes each ===\n")

    # Ablation: DR modes
    print("=== DR mode ablation ===")
    for mode in ["price_only", "incentive_only", "hybrid"]:
        run_idx += 1
        _train_and_eval(
            label=f"DR mode: {mode}",
            run_index=run_idx,
            total_runs=total_runs,
            algorithm="attention_maddpg",
            config=config,
            seed=42,
            dr_mode=mode,
            results_key=f"dr_mode_{mode}",
            results_bucket=results["ablations"],
        )

    # Ablation: attention vs no attention
    print("\n=== Attention ablation ===")
    run_idx += 1
    _train_and_eval(
        label="With attention (Attention-MADDPG)",
        run_index=run_idx,
        total_runs=total_runs,
        algorithm="attention_maddpg",
        config=config,
        seed=42,
        results_key="with_attention",
        results_bucket=results["ablations"],
    )
    run_idx += 1
    _train_and_eval(
        label="Without attention (MADDPG)",
        run_index=run_idx,
        total_runs=total_runs,
        algorithm="maddpg",
        config=config,
        seed=42,
        results_key="without_attention",
        results_bucket=results["ablations"],
    )

    # Ablation: MARL vs single-agent
    print("\n=== MARL vs single-agent ===")
    run_idx += 1
    _train_and_eval(
        label="MARL (Attention-MADDPG)",
        run_index=run_idx,
        total_runs=total_runs,
        algorithm="attention_maddpg",
        config=config,
        seed=42,
        results_key="marl",
        results_bucket=results["ablations"],
    )
    run_idx += 1
    _train_and_eval(
        label="Single-agent (DDPG)",
        run_index=run_idx,
        total_runs=total_runs,
        algorithm="ddpg",
        config=config,
        seed=42,
        results_key="single_agent_ddpg",
        results_bucket=results["ablations"],
    )

    # Robustness: multi-seed
    print("\n=== Multi-seed robustness ===")
    seed_metrics = []
    for s in seeds:
        run_idx += 1
        label = f"Multi-seed robustness (seed={s})"
        print(f"\n>>> Run {run_idx}/{total_runs}: {label}")
        agent, history = train_rl(
            "attention_maddpg",
            config,
            seed=s,
            run_label=label,
            show_progress=True,
        )
        metrics = evaluate_agent(agent, "attention_maddpg", config, seed=s)
        metrics["training_history"] = history
        seed_metrics.append(metrics)
        print(f">>> Done seed={s} | cost: {metrics['total_cost']:.2f}")

    keys = [
        k for k in seed_metrics[0]
        if not k.endswith("_std") and k != "training_history" and isinstance(seed_metrics[0][k], (int, float))
    ]
    results["robustness"]["multi_seed"] = {
        "seeds": list(seeds),
        "per_seed": [
            {
                "seed": seeds[i],
                **{k: float(m[k]) for k in keys},
            }
            for i, m in enumerate(seed_metrics)
        ],
        **{
            k: {
                "mean": sum(m[k] for m in seed_metrics) / len(seed_metrics),
                "std": float(
                    (
                        sum(
                            (m[k] - sum(m2[k] for m2 in seed_metrics) / len(seed_metrics)) ** 2
                            for m in seed_metrics
                        )
                        / len(seed_metrics)
                    )
                    ** 0.5
                ),
            }
            for k in keys
        },
    }

    # Stress tests
    print("\n=== Stress tests ===")
    for stress in stress_cfg:
        run_idx += 1
        cfg = copy.deepcopy(config)
        name = stress["name"]
        if name == "price_spike":
            cfg.setdefault("environment", {}).setdefault("uncertainty", {})["price_forecast_error"] = 0.15
        elif name == "pv_cloudy":
            cfg["environment"]["uncertainty"]["pv_forecast_error"] = stress.get("pv_forecast_error", 0.25)
        elif name == "heat_wave":
            cfg["environment"]["max_grid_import_kw"] = cfg["environment"].get("max_grid_import_kw", 50) * 0.9

        _train_and_eval(
            label=f"Stress test: {name}",
            run_index=run_idx,
            total_runs=total_runs,
            algorithm="attention_maddpg",
            config=cfg,
            seed=42,
            results_key=name,
            results_bucket=results["robustness"],
        )

    save_results(results, out_dir / "ablation_results.json")
    print(f"\n=== All {total_runs} runs complete ===")
    print(f"Saved ablation results to {out_dir / 'ablation_results.json'}")


if __name__ == "__main__":
    main()
