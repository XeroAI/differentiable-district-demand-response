#!/usr/bin/env python
"""Multi-seed MARL (Attention-MADDPG) vs single-agent DDPG comparison."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.training.trainer import (
    evaluate_agent,
    load_config,
    save_results,
    train_rl,
)
from hybrid_dr.utils.device import print_device_info


def _stats(vals: list[float]) -> dict:
    arr = np.array(vals, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _update_summary(results: dict) -> None:
    marl_costs = [s["attention_maddpg"]["total_cost"] for s in results["seeds"]]
    ddpg_costs = [s["ddpg"]["total_cost"] for s in results["seeds"]]
    marl_peaks = [s["attention_maddpg"]["peak_demand_kw"] for s in results["seeds"]]
    ddpg_peaks = [s["ddpg"]["peak_demand_kw"] for s in results["seeds"]]
    results["summary"] = {
        "attention_maddpg": {
            "total_cost": _stats(marl_costs),
            "peak_demand_kw": _stats(marl_peaks),
        },
        "ddpg": {
            "total_cost": _stats(ddpg_costs),
            "peak_demand_kw": _stats(ddpg_peaks),
        },
        "marl_wins": sum(1 for m, d in zip(marl_costs, ddpg_costs) if m < d),
        "total_seeds": len(results["seeds"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MARL vs DDPG multi-seed comparison")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 42, 44])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    if args.quick:
        config.setdefault("training", {})["total_episodes"] = 15
        config.setdefault("training", {})["warmup_steps"] = 200
        config.setdefault("training", {})["eval_interval"] = 5

    episodes = config.get("training", {}).get("total_episodes", 200)
    total_runs = len(args.seeds) * 2  # MARL + DDPG per seed
    run_idx = 0

    out_dir = ROOT / config.get("experiment", {}).get("output_dir", "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "marl_vs_ddpg_seeds.json"

    print("=== Device ===", flush=True)
    device_info = print_device_info()

    results = {
        "device": {
            "cuda_available": device_info.cuda_available,
            "device_name": device_info.device_name,
        },
        "training_episodes_per_run": episodes,
        "seeds": [],
        "summary": {},
    }

    print(
        f"\n=== MARL vs DDPG plan: {total_runs} training runs x {episodes} episodes each ===\n",
        flush=True,
    )

    for i, seed in enumerate(args.seeds):
        print(f"\n=== Seed {seed} ({i + 1}/{len(args.seeds)}) ===", flush=True)

        run_idx += 1
        pct = 100.0 * run_idx / total_runs
        print(
            f">>> Run {run_idx}/{total_runs} ({pct:.0f}%): Attention-MADDPG (seed={seed})",
            flush=True,
        )
        marl_agent, marl_hist = train_rl(
            "attention_maddpg",
            config,
            seed=seed,
            run_label=f"MARL seed={seed}",
            show_progress=True,
        )
        print(f">>> Evaluating: Attention-MADDPG (seed={seed})", flush=True)
        marl_metrics = evaluate_agent(marl_agent, "attention_maddpg", config, seed=seed)
        marl_metrics["training_history"] = marl_hist
        print(
            f">>> Done Attention-MADDPG seed={seed} | cost: {marl_metrics['total_cost']:.2f} | "
            f"peak: {marl_metrics['peak_demand_kw']:.2f} kW",
            flush=True,
        )

        run_idx += 1
        pct = 100.0 * run_idx / total_runs
        print(
            f"\n>>> Run {run_idx}/{total_runs} ({pct:.0f}%): DDPG (seed={seed})",
            flush=True,
        )
        ddpg_agent, ddpg_hist = train_rl(
            "ddpg",
            config,
            seed=seed,
            run_label=f"DDPG seed={seed}",
            show_progress=True,
        )
        print(f">>> Evaluating: DDPG (seed={seed})", flush=True)
        ddpg_metrics = evaluate_agent(ddpg_agent, "ddpg", config, seed=seed)
        ddpg_metrics["training_history"] = ddpg_hist
        print(
            f">>> Done DDPG seed={seed} | cost: {ddpg_metrics['total_cost']:.2f} | "
            f"peak: {ddpg_metrics['peak_demand_kw']:.2f} kW",
            flush=True,
        )

        results["seeds"].append({
            "seed": seed,
            "attention_maddpg": marl_metrics,
            "ddpg": ddpg_metrics,
        })

        print(
            f">>> Seed {seed} complete | MARL cost: {marl_metrics['total_cost']:.2f} | "
            f"DDPG cost: {ddpg_metrics['total_cost']:.2f}",
            flush=True,
        )

    _update_summary(results)
    save_results(results, out_path)

    s = results["summary"]
    print(f"\n=== All {total_runs} runs complete ===", flush=True)
    print(f"=== Summary ({len(args.seeds)} seeds, {episodes} episodes each) ===", flush=True)
    print(
        f"Attention-MADDPG cost: {s['attention_maddpg']['total_cost']['mean']:.2f} "
        f"± {s['attention_maddpg']['total_cost']['std']:.2f} "
        f"(median {s['attention_maddpg']['total_cost']['median']:.2f})",
        flush=True,
    )
    print(
        f"DDPG cost: {s['ddpg']['total_cost']['mean']:.2f} "
        f"± {s['ddpg']['total_cost']['std']:.2f} "
        f"(median {s['ddpg']['total_cost']['median']:.2f})",
        flush=True,
    )
    print(f"MARL wins on cost: {s['marl_wins']}/{s['total_seeds']} seeds", flush=True)
    print(f"Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
