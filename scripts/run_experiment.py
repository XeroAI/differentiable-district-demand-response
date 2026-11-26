#!/usr/bin/env python
"""Run main hybrid DR experiments and baselines."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid DR MARL experiments")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--episodes", type=int, default=None, help="Override training episodes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Fast demo run")
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    if args.episodes:
        config.setdefault("training", {})["total_episodes"] = args.episodes
    if args.quick:
        config.setdefault("training", {})["total_episodes"] = 15
        config.setdefault("training", {})["eval_interval"] = 5
        config.setdefault("training", {})["warmup_steps"] = 200

    out_dir = ROOT / config.get("experiment", {}).get("output_dir", "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Device ===")
    device_info = print_device_info()
    results = {
        "config": str(args.config),
        "seed": args.seed,
        "device": {
            "cuda_available": device_info.cuda_available,
            "device_name": device_info.device_name,
            "note": device_info.note,
        },
        "methods": {},
    }

    print("=== Baselines ===")
    for name in ["rbc", "adaptive_mpc", "forecast_only"]:
        print(f"Evaluating {name}...")
        results["methods"][name] = evaluate_baseline(name, config, seed=args.seed)

    print("=== RL Methods ===")
    rl_methods = [
        ("ddpg", "ddpg"),
        ("maddpg", "maddpg"),
        ("mappo", "mappo"),
        ("attention_maddpg", "attention_maddpg"),
    ]
    for label, algo in rl_methods:
        print(f"Training {label}...")
        agent, history = train_rl(algo, config, seed=args.seed)
        metrics = evaluate_agent(agent, algo, config, seed=args.seed)
        results["methods"][label] = metrics
        results["methods"][label]["training_history"] = history

    save_results(results, out_dir / "main_results.json")
    print(f"Saved results to {out_dir / 'main_results.json'}")


if __name__ == "__main__":
    main()
