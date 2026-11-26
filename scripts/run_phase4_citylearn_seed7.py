#!/usr/bin/env python
"""Phase 4 M10: complete CityLearn seed-7 Attention-MADDPG with native KPIs.

Trains only attention_maddpg at seed=7, merges native KPIs into
citylearn_multiseed_results.json, and writes citylearn_results_seed7_attention.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "run_citylearn_experiment",
    ROOT / "scripts" / "run_citylearn_experiment.py",
)
_cl = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_cl)
build_citylearn_env = _cl.build_citylearn_env
evaluate_citylearn_with_native_kpis = _cl.evaluate_citylearn_with_native_kpis

from hybrid_dr.env.citylearn_env import CITYLEARN_AVAILABLE  # noqa: E402
from hybrid_dr.training.trainer import load_config, save_results, train_rl  # noqa: E402
from hybrid_dr.utils.device import print_device_info  # noqa: E402
import hybrid_dr.training.trainer as trainer_mod  # noqa: E402


def merge_multiseed(native: dict, wrapper: dict) -> None:
    path = ROOT / "results" / "citylearn_multiseed_results.json"
    ms = json.loads(path.read_text(encoding="utf-8"))
    attn = ms["methods"]["attention_maddpg"]
    per = attn["per_seed"]["7"]
    per["total_cost"] = float(wrapper["total_cost"])
    per["peak_demand_kw"] = float(wrapper["peak_demand_kw"])
    per["par"] = float(wrapper["par"])
    per["self_sufficiency_mean"] = float(wrapper["self_sufficiency_mean"])
    per["native_cost_total"] = float(native.get("cost_total"))
    per["native_electricity"] = float(native.get("electricity_consumption_total"))
    per["native_daily_peak"] = float(native.get("daily_peak_average"))

    # Recompute attention native means over 3 seeds
    natives = []
    elecs = []
    peaks = []
    costs = []
    wrap_peaks = []
    pars = []
    suffs = []
    for s in ("42", "7", "123"):
        row = attn["per_seed"][s]
        costs.append(row["total_cost"])
        wrap_peaks.append(row["peak_demand_kw"])
        pars.append(row["par"])
        suffs.append(row["self_sufficiency_mean"])
        if row.get("native_cost_total") is not None:
            natives.append(row["native_cost_total"])
            elecs.append(row["native_electricity"])
            peaks.append(row["native_daily_peak"])

    attn["total_cost_mean"] = float(np.mean(costs))
    attn["total_cost_std"] = float(np.std(costs))
    attn["peak_demand_kw_mean"] = float(np.mean(wrap_peaks))
    attn["peak_demand_kw_std"] = float(np.std(wrap_peaks))
    attn["par_mean"] = float(np.mean(pars))
    attn["par_std"] = float(np.std(pars))
    attn["self_sufficiency_mean"] = float(np.mean(suffs))
    attn["self_sufficiency_std"] = float(np.std(suffs))
    attn["native_cost_total_mean"] = float(np.mean(natives))
    attn["native_cost_total_std"] = float(np.std(natives))
    attn["native_cost_total_n"] = len(natives)
    attn["native_electricity_mean"] = float(np.mean(elecs))
    attn["native_electricity_std"] = float(np.std(elecs))
    attn["native_daily_peak_mean"] = float(np.mean(peaks))
    attn["native_daily_peak_std"] = float(np.std(peaks))
    ms["note"] = (
        "Aggregated seeds 42/7/123. Seed-7 Attention native KPIs completed in Phase 4 (M10)."
    )
    path.write_text(json.dumps(ms, indent=2), encoding="utf-8")
    print("Updated", path)
    print(
        "Attention native mean±std over",
        len(natives),
        "seeds:",
        attn["native_cost_total_mean"],
        "±",
        attn["native_cost_total_std"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/citylearn.yaml")
    parser.add_argument("--seed", type=int, default=7)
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

    print("CITYLEARN_AVAILABLE", CITYLEARN_AVAILABLE)
    print_device_info()

    original_build = trainer_mod.build_env
    trainer_mod.build_env = lambda cfg, seed, dr_mode=None, backend=None, fix_alpha=None: build_citylearn_env(
        cfg, seed, dr_mode or "hybrid"
    )
    try:
        print(f"Training Attention-MADDPG CityLearn seed={args.seed}")
        agent, history = train_rl(
            "attention_maddpg",
            config,
            seed=args.seed,
            run_label=f"CityLearn Attention seed{args.seed}",
            show_progress=True,
        )
        metrics = evaluate_citylearn_with_native_kpis(
            agent, "attention_maddpg", config, seed=args.seed
        )
        metrics["training_history"] = history
    finally:
        trainer_mod.build_env = original_build

    out = {
        "benchmark": "citylearn_v2" if CITYLEARN_AVAILABLE else "citylearn_compat",
        "seed": args.seed,
        "method": "attention_maddpg",
        "phase": 4,
        "methods": {"attention_maddpg": metrics},
    }
    out_path = ROOT / "results" / f"citylearn_results_seed{args.seed}_attention.json"
    save_results(out, out_path)
    print("Saved", out_path)

    native = metrics.get("native_citylearn_kpis", {})
    if not native:
        print("WARNING: no native KPIs returned; multiseed not merged")
        return
    merge_multiseed(native, metrics)


if __name__ == "__main__":
    main()
