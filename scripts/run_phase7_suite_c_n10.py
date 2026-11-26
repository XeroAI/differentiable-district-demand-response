#!/usr/bin/env python
"""Phase 7: n=10 Suite C under Phase 6 physics (Attention / MADDPG / DDPG).

Does not overwrite marl_vs_ddpg_seeds.json. Writes phase7_suite_c_n10.json
and phase7_suite_c_stats.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.training.trainer import evaluate_agent, load_config, train_rl  # noqa: E402
from hybrid_dr.utils.device import print_device_info  # noqa: E402


def iqm(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n < 4:
        return float(np.mean(x))
    lo = n // 4
    hi = n - lo
    return float(np.mean(x[lo:hi]))


def boot_iqm(x: np.ndarray, n_boot: int = 5000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    samples = [iqm(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)]
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "iqm": iqm(x),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "std": float(np.std(x)),
        "iqm_boot_lo": float(lo),
        "iqm_boot_hi": float(hi),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase6.yaml")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument(
        "--seeds",
        default="11,22,33,42,44,55,66,77,88,99",
        help="Comma-separated seeds (default 10)",
    )
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    if args.episodes:
        config.setdefault("training", {})["total_episodes"] = args.episodes
    if args.quick:
        config.setdefault("training", {})["total_episodes"] = 15
        config.setdefault("training", {})["warmup_steps"] = 200
        config.setdefault("training", {})["eval_interval"] = 5

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = ["attention_maddpg", "maddpg", "ddpg"]
    print_device_info()

    out = {
        "phase": 7,
        "item": "M5_n10",
        "config": args.config,
        "physics_version": config.get("environment", {}).get("physics_version"),
        "episodes": config.get("training", {}).get("total_episodes", 200),
        "seeds": seeds,
        "methods": methods,
        "note": "Paired Attention/MADDPG/DDPG under Phase 6 physics. Independent of legacy Suite C.",
        "per_seed": [],
    }

    path = ROOT / "results" / "phase7_suite_c_n10.json"
    for si, seed in enumerate(seeds, 1):
        row = {"seed": seed}
        for algo in methods:
            label = f"P7 {algo} seed{seed}"
            print(f"\n=== [{si}/{len(seeds)}] {label} ===")
            agent, hist = train_rl(
                algo,
                config,
                seed=seed,
                run_label=label,
                show_progress=True,
            )
            metrics = evaluate_agent(agent, algo, config, seed=seed)
            metrics["training_history"] = hist
            row[algo] = metrics
            print(
                f"done {algo}: cost={metrics['total_cost']:.2f} "
                f"cps={metrics.get('cost_per_served', float('nan')):.4f}"
            )
        out["per_seed"].append(row)
        # Checkpoint after each seed
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("Checkpoint wrote", path)

    # Aggregate stats
    costs = {m: [] for m in methods}
    cps = {m: [] for m in methods}
    for row in out["per_seed"]:
        for m in methods:
            costs[m].append(float(row[m]["total_cost"]))
            cps[m].append(float(row[m].get("cost_per_served", np.nan)))

    stats_out = {
        "phase": 7,
        "n": len(seeds),
        "seeds": seeds,
        "total_cost": {m: boot_iqm(np.array(costs[m]), seed=40 + i) for i, m in enumerate(methods)},
        "cost_per_served": {
            m: boot_iqm(np.array(cps[m]), seed=50 + i) for i, m in enumerate(methods)
        },
        "wins_total_cost": {
            "attention_vs_ddpg": int(
                np.sum(np.array(costs["attention_maddpg"]) < np.array(costs["ddpg"]))
            ),
            "attention_vs_maddpg": int(
                np.sum(np.array(costs["attention_maddpg"]) < np.array(costs["maddpg"]))
            ),
            "maddpg_vs_ddpg": int(
                np.sum(np.array(costs["maddpg"]) < np.array(costs["ddpg"]))
            ),
        },
        "wilcoxon_total_cost": {
            "attention_vs_ddpg": {
                "statistic": float(
                    stats.wilcoxon(costs["attention_maddpg"], costs["ddpg"]).statistic
                ),
                "pvalue": float(
                    stats.wilcoxon(costs["attention_maddpg"], costs["ddpg"]).pvalue
                ),
            },
            "attention_vs_maddpg": {
                "statistic": float(
                    stats.wilcoxon(costs["attention_maddpg"], costs["maddpg"]).statistic
                ),
                "pvalue": float(
                    stats.wilcoxon(costs["attention_maddpg"], costs["maddpg"]).pvalue
                ),
            },
        },
    }
    stats_path = ROOT / "results" / "phase7_suite_c_stats.json"
    stats_path.write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", path)
    print("Wrote", stats_path)
    print(json.dumps(stats_out["total_cost"], indent=2))
    print("Wilcoxon", stats_out["wilcoxon_total_cost"])


if __name__ == "__main__":
    main()
