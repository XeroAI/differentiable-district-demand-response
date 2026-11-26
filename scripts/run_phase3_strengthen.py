#!/usr/bin/env python
"""Strengthen Phase-3 evidence for IEEE Access claims.

1) Multi-seed free-alpha vs pinned-alpha hybrid (Attention-MADDPG)
2) Instrumented Suite-A style Attention + MADDPG (seed 42)

Merges into results/phase3_strengthen.json (does not overwrite Suite A/B frozen JSON).
Skips runs already present unless --force.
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
    save_results,
    train_rl,
)
from hybrid_dr.utils.device import print_device_info  # noqa: E402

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


def _pick(m: dict) -> dict:
    out = {k: m[k] for k in AUDIT_KEYS if k in m}
    for k in AUDIT_KEYS:
        sk = f"{k}_std"
        if sk in m:
            out[sk] = m[sk]
    return out


def _summarize(rows: list[dict], keys: list[str]) -> dict:
    import numpy as np

    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows if k in r], dtype=float)
        if len(vals) == 0:
            continue
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std())
        out[f"{k}_median"] = float(np.median(vals))
        out[f"{k}_min"] = float(vals.min())
        out[f"{k}_max"] = float(vals.max())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Strengthen Phase-3 Access evidence")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--seeds",
        default="11,22,33",
        help="Extra seeds for free vs pinned (seed 42 loaded from phase3_accounting if present)",
    )
    parser.add_argument("--skip-suite-a", action="store_true")
    parser.add_argument("--skip-multiseed", action="store_true")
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
    out_path = out_dir / "phase3_strengthen.json"
    phase3_path = out_dir / "phase3_accounting.json"

    if out_path.exists() and not args.force:
        results = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        results = {
            "phase": "3_strengthen",
            "training_episodes": episodes,
            "multi_seed_alpha": {"free_hybrid": {}, "pinned_hybrid": {}, "summary": {}},
            "suite_a_instrumented": {},
        }

    results["training_episodes"] = episodes
    results.setdefault("multi_seed_alpha", {"free_hybrid": {}, "pinned_hybrid": {}, "summary": {}})
    results.setdefault("suite_a_instrumented", {})

    print("=== Device ===")
    print_device_info()

    # Seed 42 from existing Phase-3 file if available
    if phase3_path.exists():
        p3 = json.loads(phase3_path.read_text(encoding="utf-8"))
        if "42" not in results["multi_seed_alpha"]["free_hybrid"] or args.force:
            if "hybrid" in p3.get("dr_modes", {}):
                row = _pick(p3["dr_modes"]["hybrid"])
                row["seed"] = 42
                row["source"] = "phase3_accounting.json"
                results["multi_seed_alpha"]["free_hybrid"]["42"] = row
                print("Loaded seed 42 free hybrid from phase3_accounting.json")
        if "42" not in results["multi_seed_alpha"]["pinned_hybrid"] or args.force:
            if "hybrid_alpha_pinned" in p3.get("alpha_pinned", {}):
                row = _pick(p3["alpha_pinned"]["hybrid_alpha_pinned"])
                row["seed"] = 42
                row["source"] = "phase3_accounting.json"
                results["multi_seed_alpha"]["pinned_hybrid"]["42"] = row
                print("Loaded seed 42 pinned hybrid from phase3_accounting.json")
        save_results(results, out_path)

    extra_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if not args.skip_multiseed:
        jobs = []
        for seed in extra_seeds:
            for mode_key, fix_a in (("free_hybrid", None), ("pinned_hybrid", 1.0)):
                if str(seed) in results["multi_seed_alpha"][mode_key] and not args.force:
                    print(f"Skip existing {mode_key} seed={seed}")
                    continue
                jobs.append((seed, mode_key, fix_a))

        total = len(jobs)
        for i, (seed, mode_key, fix_a) in enumerate(jobs, start=1):
            label = f"Attention {mode_key} seed={seed}"
            print(f"\n=== [{i}/{total}] {label} | episodes={episodes} ===")
            agent, history = train_rl(
                "attention_maddpg",
                config,
                seed=seed,
                dr_mode="hybrid",
                fix_alpha=fix_a,
                run_label=label,
                show_progress=True,
            )
            metrics = evaluate_agent(
                agent,
                "attention_maddpg",
                config,
                seed=seed,
                dr_mode="hybrid",
                fix_alpha=fix_a,
            )
            row = _pick(metrics)
            row["seed"] = seed
            row["fix_alpha"] = fix_a
            row["training_history"] = history
            results["multi_seed_alpha"][mode_key][str(seed)] = row
            save_results(results, out_path)
            print(
                f"Done {mode_key} seed={seed} | gross={row['gross_cost']:.3f} | "
                f"G={row['energy_grid_import']:.1f} | alpha={row['alpha_mean']:.3f}"
            )

    # Summaries over available seeds
    free_rows = list(results["multi_seed_alpha"]["free_hybrid"].values())
    pin_rows = list(results["multi_seed_alpha"]["pinned_hybrid"].values())
    sum_keys = [
        "gross_cost",
        "energy_grid_import",
        "energy_load_served",
        "energy_flex_reduced",
        "peak_demand_kw",
        "alpha_mean",
        "cost_per_served",
    ]
    results["multi_seed_alpha"]["summary"] = {
        "seeds_free": sorted(int(s) for s in results["multi_seed_alpha"]["free_hybrid"]),
        "seeds_pinned": sorted(int(s) for s in results["multi_seed_alpha"]["pinned_hybrid"]),
        "free_hybrid": _summarize(free_rows, sum_keys),
        "pinned_hybrid": _summarize(pin_rows, sum_keys),
        "pinned_wins_gross": sum(
            1
            for s in set(results["multi_seed_alpha"]["free_hybrid"])
            & set(results["multi_seed_alpha"]["pinned_hybrid"])
            if results["multi_seed_alpha"]["pinned_hybrid"][s]["gross_cost"]
            < results["multi_seed_alpha"]["free_hybrid"][s]["gross_cost"]
        ),
        "n_paired": len(
            set(results["multi_seed_alpha"]["free_hybrid"])
            & set(results["multi_seed_alpha"]["pinned_hybrid"])
        ),
    }
    save_results(results, out_path)

    if not args.skip_suite_a:
        for algo, key in (("attention_maddpg", "attention_maddpg"), ("maddpg", "maddpg")):
            if key in results["suite_a_instrumented"] and not args.force:
                print(f"Skip existing suite-A {key}")
                continue
            label = f"SuiteA instrumented {key}"
            print(f"\n=== {label} | episodes={episodes} ===")
            agent, history = train_rl(
                algo,
                config,
                seed=42,
                dr_mode="hybrid",
                run_label=label,
                show_progress=True,
            )
            metrics = evaluate_agent(agent, algo, config, seed=42, dr_mode="hybrid")
            row = _pick(metrics)
            row["algorithm"] = algo
            row["seed"] = 42
            row["training_history"] = history
            results["suite_a_instrumented"][key] = row
            save_results(results, out_path)
            print(
                f"Done {key} | gross={row['gross_cost']:.3f} | "
                f"served={row['energy_load_served']:.1f} | "
                f"G={row['energy_grid_import']:.1f} | flex={row['energy_flex_reduced']:.1f}"
            )

    save_results(results, out_path)
    print(f"\nSaved {out_path}")
    print("Summary:", json.dumps(results["multi_seed_alpha"]["summary"], indent=2)[:2000])


if __name__ == "__main__":
    main()
