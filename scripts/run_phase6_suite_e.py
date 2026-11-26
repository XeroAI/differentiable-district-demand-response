#!/usr/bin/env python
"""Phase 6 Suite E: evidence under corrected physics (does not overwrite Suites A–D).

Runs baselines + RL main comparison, DR-mode ablation, and attention on/off.
Writes results/phase6_suite_e.json.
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
    evaluate_baseline,
    load_config,
    train_rl,
)
from hybrid_dr.utils.device import print_device_info  # noqa: E402


def _slim(metrics: dict) -> dict:
    skip = {"training_history"}
    return {k: v for k, v in metrics.items() if k not in skip}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase6.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument(
        "--only",
        choices=["all", "main", "dr", "attn"],
        default="all",
        help="Subset of Suite E runs",
    )
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    if args.episodes:
        config.setdefault("training", {})["total_episodes"] = args.episodes
    if args.quick:
        config.setdefault("training", {})["total_episodes"] = 15
        config.setdefault("training", {})["warmup_steps"] = 200
        config.setdefault("training", {})["eval_interval"] = 5

    print_device_info()
    print(
        "Phase 6 physics:",
        config.get("environment", {}).get("physics_version"),
        "flex:",
        config.get("environment", {}).get("flex_mode"),
        "floor:",
        config.get("environment", {}).get("served_energy_floor"),
    )

    out: dict = {
        "phase": 6,
        "suite": "E",
        "config": args.config,
        "seed": args.seed,
        "physics_version": config.get("environment", {}).get("physics_version"),
        "flex_mode": config.get("environment", {}).get("flex_mode"),
        "served_energy_floor": config.get("environment", {}).get("served_energy_floor"),
        "episodes": config.get("training", {}).get("total_episodes", 200),
        "note": "Corrected ESS sign + conserving flex + served-energy floor. Independent of Suites A–D.",
        "main": {},
        "dr_mode": {},
        "attention_ablation": {},
    }

    if args.only in {"all", "main"}:
        for name in ["rbc", "adaptive_mpc", "forecast_only"]:
            print(f"\n=== Baseline {name} ===")
            out["main"][name] = _slim(evaluate_baseline(name, config, seed=args.seed))
            print(
                f"{name}: cost={out['main'][name]['total_cost']:.2f} "
                f"cps={out['main'][name].get('cost_per_served', float('nan')):.4f} "
                f"served_frac={out['main'][name].get('served_frac_mean', float('nan')):.3f}"
            )

        for algo in ["ddpg", "mappo", "maddpg", "attention_maddpg"]:
            print(f"\n=== Train {algo} ===")
            agent, hist = train_rl(
                algo,
                config,
                seed=args.seed,
                run_label=f"P6 {algo}",
                show_progress=True,
            )
            metrics = evaluate_agent(agent, algo, config, seed=args.seed)
            metrics["training_history"] = hist
            out["main"][algo] = metrics
            print(
                f"{algo}: cost={metrics['total_cost']:.2f} "
                f"cps={metrics.get('cost_per_served', float('nan')):.4f} "
                f"served_frac={metrics.get('served_frac_mean', float('nan')):.3f} "
                f"G={metrics.get('energy_grid_import', float('nan')):.1f}"
            )

    if args.only in {"all", "dr"}:
        for mode in ["price_only", "incentive_only", "hybrid"]:
            print(f"\n=== DR mode {mode} ===")
            agent, hist = train_rl(
                "attention_maddpg",
                config,
                seed=args.seed,
                dr_mode=mode,
                run_label=f"P6 DR {mode}",
                show_progress=True,
            )
            metrics = evaluate_agent(
                agent, "attention_maddpg", config, seed=args.seed, dr_mode=mode
            )
            metrics["training_history"] = hist
            out["dr_mode"][mode] = metrics
            print(
                f"{mode}: cost={metrics['total_cost']:.2f} "
                f"cps={metrics.get('cost_per_served', float('nan')):.4f}"
            )

    if args.only in {"all", "attn"}:
        print("\n=== Attention on/off ===")
        agent_a, hist_a = train_rl(
            "attention_maddpg",
            config,
            seed=args.seed,
            run_label="P6 attn on",
            show_progress=True,
        )
        m_a = evaluate_agent(agent_a, "attention_maddpg", config, seed=args.seed)
        m_a["training_history"] = hist_a
        out["attention_ablation"]["with_attention"] = m_a

        agent_m, hist_m = train_rl(
            "maddpg",
            config,
            seed=args.seed,
            run_label="P6 attn off",
            show_progress=True,
        )
        m_m = evaluate_agent(agent_m, "maddpg", config, seed=args.seed)
        m_m["training_history"] = hist_m
        out["attention_ablation"]["without_attention"] = m_m
        print(
            f"attn={m_a['total_cost']:.2f} vs maddpg={m_m['total_cost']:.2f} "
            f"(cps {m_a.get('cost_per_served'):.4f} vs {m_m.get('cost_per_served'):.4f})"
        )

    path = ROOT / "results" / "phase6_suite_e.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", path)


if __name__ == "__main__":
    main()
