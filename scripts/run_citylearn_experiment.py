#!/usr/bin/env python
"""Run Attention-MADDPG and baselines on CityLearn v2 benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.env.citylearn_compat_env import CityLearnCompatEnv
from hybrid_dr.env.citylearn_env import CITYLEARN_AVAILABLE, HybridDRCityLearnEnv
from hybrid_dr.env.district_env import EnvConfig
from hybrid_dr.training.trainer import (
    load_config,
    save_results,
    train_rl,
    _aggregate_summaries,
)
from hybrid_dr.utils.device import print_device_info


def build_citylearn_env(config: dict, seed: int, dr_mode: str = "hybrid"):
    env_cfg = config.get("environment", {})
    if dr_mode:
        env_cfg = {**env_cfg, "dr_mode": dr_mode}
    ec = EnvConfig(
        num_households=env_cfg.get("num_households", 3),
        episode_steps=env_cfg.get("episode_steps", 24),
        max_grid_import_kw=env_cfg.get("max_grid_import_kw", 50.0),
        comfort_tolerance=env_cfg.get("comfort_tolerance", 0.15),
        dr_mode=env_cfg.get("dr_mode", "hybrid"),
        pv_capacity_kw=env_cfg.get("pv_capacity_kw", 8.0),
        pv_forecast_error=env_cfg.get("uncertainty", {}).get("pv_forecast_error", 0.12),
        price_forecast_error=env_cfg.get("uncertainty", {}).get("price_forecast_error", 0.08),
        reward_weights=config.get("reward_weights"),
        peak_target_kw=env_cfg.get("peak_target_kw"),
        actuate_cooling=bool(
            env_cfg.get("actuate_cooling", config.get("citylearn", {}).get("actuate_cooling", False))
        ),
    )
    if CITYLEARN_AVAILABLE:
        cl_cfg = config.get("citylearn", {})
        return HybridDRCityLearnEnv(
            config=ec,
            seed=seed,
            schema=cl_cfg.get("schema", "citylearn_challenge_2023_phase_2_local_evaluation"),
            simulation_end_time_step=cl_cfg.get("simulation_end_time_step", 24),
        )
    print("NOTE: citylearn package unavailable; using CityLearn-compatible fallback env.", flush=True)
    return CityLearnCompatEnv(config=ec, seed=seed)


def evaluate_citylearn_with_native_kpis(agent, algorithm: str, config: dict, seed: int) -> dict:
    """Evaluate agent and attach official CityLearn district KPIs."""
    env = build_citylearn_env(config, seed=seed, dr_mode="hybrid")
    summaries = []
    native_rows = []
    for ep in range(5):
        obs = env.reset(seed=seed + ep)
        done = False
        while not done:
            if algorithm == "ddpg":
                flat_obs = np.concatenate(obs).astype(np.float32)
                flat_act = agent.select_action(flat_obs, noise_scale=0.0)
                act_dims = list(env.action_dims)
                expected = int(sum(act_dims))
                if len(flat_act) < expected:
                    flat_act = np.resize(flat_act, expected)
                actions = []
                idx = 0
                for d in act_dims:
                    actions.append(flat_act[idx : idx + d].astype(np.float32))
                    idx += d
            elif algorithm == "mappo":
                actions, _ = agent.select_actions(obs)
            else:
                actions = agent.select_actions(obs, noise_scale=0.0)
            obs, _, done, _ = env.step(actions)
        summaries.append(env.episode_summary())
        if CITYLEARN_AVAILABLE and hasattr(env, "native_kpis"):
            try:
                native_rows.append(env.native_kpis())
            except Exception as e:
                print(f"NOTE: native_kpis failed on eval ep {ep}: {e}", flush=True)

    # Aggregate wrapper metrics
    metrics = _aggregate_summaries(summaries)
    if native_rows:
        keys = sorted({k for row in native_rows for k in row.keys()})
        native = {}
        for k in keys:
            vals = [row[k] for row in native_rows if k in row]
            if not vals:
                continue
            arr = np.array(vals, dtype=np.float64)
            native[k] = float(arr.mean())
            native[f"{k}_std"] = float(arr.std())
        metrics["native_citylearn_kpis"] = native
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="CityLearn v2 hybrid DR experiments")
    parser.add_argument("--config", default="configs/citylearn.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if not CITYLEARN_AVAILABLE:
        print("NOTE: citylearn PyPI package not available on this platform.", flush=True)
        print("      Using CityLearn-compatible 3-building fallback (phase-2 profiles).", flush=True)
        print("      For full CityLearn on Linux/WSL: pip install citylearn", flush=True)

    config_path = ROOT / args.config
    if not config_path.exists():
        config_path = ROOT / "configs/default.yaml"
    config = load_config(config_path)
    if args.quick:
        config.setdefault("training", {})["total_episodes"] = 15
        config.setdefault("training", {})["warmup_steps"] = 200
        config.setdefault("training", {})["eval_interval"] = 5

    episodes = config.get("training", {}).get("total_episodes", 200)
    algorithms = ["ddpg", "maddpg", "attention_maddpg"]
    total_runs = len(algorithms)

    import hybrid_dr.training.trainer as trainer_mod

    original_build = trainer_mod.build_env
    trainer_mod.build_env = lambda cfg, seed, dr_mode=None, backend=None, fix_alpha=None, incentive_ref=None: build_citylearn_env(
        cfg, seed, dr_mode or "hybrid"
    )

    out_dir = ROOT / config.get("experiment", {}).get("output_dir", "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_name = config.get("experiment", {}).get("name", "citylearn_hybrid_dr")
    horizon = int(config.get("citylearn", {}).get("simulation_end_time_step", 24))
    # Week campaign writes separate files; do not overwrite 24-step frozen results.
    if "week" in str(exp_name).lower() or horizon >= 160:
        out_path = out_dir / f"citylearn_week_results_seed{args.seed}.json"
        latest_path = out_dir / "citylearn_week_results.json"
    else:
        out_path = out_dir / f"citylearn_results_seed{args.seed}.json"
        latest_path = out_dir / "citylearn_results.json"

    print("=== Device ===", flush=True)
    device_info = print_device_info()
    backend_name = "citylearn_v2" if CITYLEARN_AVAILABLE else "citylearn_compat"
    results = {
        "benchmark": backend_name,
        "schema": config.get("citylearn", {}).get("schema", "citylearn_challenge_2023_phase_2_local_evaluation"),
        "seed": args.seed,
        "training_episodes_per_run": episodes,
        "device": {
            "cuda_available": device_info.cuda_available,
            "device_name": device_info.device_name,
        },
        "methods": {},
    }

    print(
        f"\n=== CityLearn plan: {total_runs} training runs x {episodes} episodes each "
        f"| backend: {backend_name} ===\n",
        flush=True,
    )

    try:
        for run_idx, algo in enumerate(algorithms, start=1):
            pct = 100.0 * run_idx / total_runs
            print(
                f">>> Run {run_idx}/{total_runs} ({pct:.0f}%): CityLearn {algo}",
                flush=True,
            )
            agent, history = train_rl(
                algo,
                config,
                seed=args.seed,
                run_label=f"CityLearn {algo}",
                show_progress=True,
            )
            print(f">>> Evaluating: CityLearn {algo}", flush=True)
            metrics = evaluate_citylearn_with_native_kpis(agent, algo, config, seed=args.seed)
            metrics["training_history"] = history
            results["methods"][algo] = metrics
            print(
                f">>> Done {algo} | cost: {metrics['total_cost']:.2f} | "
                f"peak: {metrics['peak_demand_kw']:.2f} kW | "
                f"PAR: {metrics['par']:.2f} | "
                f"self_suff: {metrics.get('self_sufficiency_mean', 0):.3f} | "
                f"comfort: {metrics.get('comfort_violation_total', 0):.2f}",
                flush=True,
            )
            native = metrics.get("native_citylearn_kpis", {})
            if native:
                print(
                    f">>> Native KPIs {algo} | cost_total: {native.get('cost_total', float('nan')):.3f} | "
                    f"elec: {native.get('electricity_consumption_total', float('nan')):.3f} | "
                    f"discomfort: {native.get('discomfort_proportion', float('nan')):.3f} | "
                    f"daily_peak: {native.get('daily_peak_average', float('nan')):.3f}",
                    flush=True,
                )
            print(
                f">>> Overall progress: {run_idx}/{total_runs} runs complete "
                f"({100.0 * run_idx / total_runs:.0f}%)\n",
                flush=True,
            )
    finally:
        trainer_mod.build_env = original_build

    # Save only after all training runs finish (per-seed + latest alias)
    save_results(results, out_path)
    save_results(results, latest_path)
    print(f"=== All {total_runs} runs complete ===", flush=True)
    print(f"Saved CityLearn results to {out_path}", flush=True)
    print(f"Also updated latest alias: {latest_path}", flush=True)
    for algo, metrics in results["methods"].items():
        print(
            f"  {algo}: cost={metrics['total_cost']:.2f} | "
            f"peak={metrics['peak_demand_kw']:.2f} kW | PAR={metrics['par']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
