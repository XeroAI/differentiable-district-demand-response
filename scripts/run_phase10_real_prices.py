#!/usr/bin/env python
"""Download NSW1 RRP (30-min) and run Phase-10 Suite-E-style eval under real prices.

Writes:
  data/aemo_nsw1_rrp_30min.csv
  results/phase10_suite_e_real_prices.json
  results/phase10_mpc_real_prices.json

Does not overwrite Suites A–E / Phase 7 / Phase 9 JSON.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.data.aemo_prices import download_nsw1_rrp_series, fetch_aemo_prices  # noqa: E402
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


def ensure_real_cache(config: dict) -> dict:
    aemo = config.setdefault("aemo", {})
    cache = Path(aemo.get("cache_path", "data/aemo_nsw1_rrp_30min.csv"))
    if not cache.is_absolute():
        cache = ROOT / cache
    aemo["cache_path"] = str(cache)
    prices = fetch_aemo_prices(
        region=aemo.get("region", "NSW1"),
        start_date=aemo.get("start_date", "2023-01-01"),
        end_date=aemo.get("end_date", "2025-01-01"),
        cache_path=cache,
        prefer_real=True,
        allow_synthetic_fallback=False,
        fallback_seed=int(aemo.get("fallback_seed", 42)),
    )
    meta = {
        "n_prices": int(len(prices)),
        "price_mean": float(prices.mean()),
        "price_std": float(prices.std()),
        "price_min": float(prices.min()),
        "price_max": float(prices.max()),
        "cache_path": str(cache),
        "source": "aemo_nsw1_rrp",
    }
    print("Real NSW1 RRP cache:", meta)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase6_real_prices.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument(
        "--only",
        choices=["all", "prices", "main", "dr", "attn", "mpc", "seeds"],
        default="all",
    )
    parser.add_argument(
        "--seed-list",
        default="42,7,123",
        help="Comma seeds for --only seeds (3-seed sanity)",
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
    price_meta = ensure_real_cache(config)
    if args.only == "prices":
        return

    out: dict = {
        "phase": 10,
        "item": "suite_e_real_prices",
        "config": args.config,
        "seed": args.seed,
        "physics_version": config.get("environment", {}).get("physics_version"),
        "price_meta": price_meta,
        "episodes": config.get("training", {}).get("total_episodes", 200),
        "note": (
            "Phase-6 physics under real NSW1 RRP (aemo_nsw1_rrp). "
            "Independent of Suites A–E synthetic-driver JSON."
        ),
        "main": {},
        "dr_mode": {},
        "attention_ablation": {},
        "mpc": {},
        "multiseed": {},
    }

    if args.only in {"all", "main"}:
        for name in ["rbc", "adaptive_mpc", "forecast_only", "short_horizon_mpc"]:
            print(f"\n=== baseline {name} ===")
            out["main"][name] = _slim(evaluate_baseline(name, config, seed=args.seed))
            print(name, out["main"][name].get("total_cost"))

        for algo in ["ddpg", "maddpg", "attention_maddpg", "mappo"]:
            print(f"\n=== train {algo} ===")
            agent, _ = train_rl(algo, config, seed=args.seed, dr_mode="hybrid")
            out["main"][algo] = _slim(
                evaluate_agent(agent, algo, config, seed=args.seed, dr_mode="hybrid")
            )
            print(algo, out["main"][algo].get("total_cost"))

    if args.only in {"all", "dr"}:
        for mode in ["price_only", "hybrid", "incentive_only"]:
            print(f"\n=== DR {mode} ===")
            agent, _ = train_rl("attention_maddpg", config, seed=args.seed, dr_mode=mode)
            out["dr_mode"][mode] = _slim(
                evaluate_agent(
                    agent, "attention_maddpg", config, seed=args.seed, dr_mode=mode
                )
            )

    if args.only in {"all", "attn"}:
        for label, algo in [("with_attention", "attention_maddpg"), ("without_attention", "maddpg")]:
            print(f"\n=== attn {label} ===")
            agent, _ = train_rl(algo, config, seed=args.seed, dr_mode="hybrid")
            out["attention_ablation"][label] = _slim(
                evaluate_agent(agent, algo, config, seed=args.seed, dr_mode="hybrid")
            )

    if args.only in {"all", "mpc"}:
        for h in [6, 12, 24]:
            key = f"short_horizon_mpc_h{h}"
            print(f"\n=== {key} ===")
            cfg = copy.deepcopy(config)
            cfg.setdefault("environment", {})["mpc_horizon"] = h
            out["mpc"][key] = _slim(evaluate_baseline("short_horizon_mpc", cfg, seed=args.seed))
            out["mpc"][key]["mpc_horizon"] = h

    if args.only in {"all", "seeds"}:
        seeds = [int(s.strip()) for s in args.seed_list.split(",") if s.strip()]
        for seed in seeds:
            out["multiseed"][str(seed)] = {}
            for algo in ["ddpg", "maddpg", "attention_maddpg"]:
                print(f"\n=== seed {seed} {algo} ===")
                agent, _ = train_rl(algo, config, seed=seed, dr_mode="hybrid")
                out["multiseed"][str(seed)][algo] = _slim(
                    evaluate_agent(agent, algo, config, seed=seed, dr_mode="hybrid")
                )

    path = ROOT / "results" / "phase10_suite_e_real_prices.json"
    # Merge if partial run
    if path.exists() and args.only != "all":
        prev = json.loads(path.read_text(encoding="utf-8"))
        for key in ["main", "dr_mode", "attention_ablation", "mpc", "multiseed"]:
            if out.get(key):
                prev.setdefault(key, {}).update(out[key])
            elif key in prev:
                out[key] = prev[key]
        out["price_meta"] = out.get("price_meta") or prev.get("price_meta")
        for key in ["main", "dr_mode", "attention_ablation", "mpc", "multiseed"]:
            if prev.get(key) and not out.get(key):
                out[key] = prev[key]
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", path)

    # Convenience MPC-only sidecar when mpc section filled
    if out.get("mpc"):
        mpc_path = ROOT / "results" / "phase10_mpc_real_prices.json"
        mpc_path.write_text(
            json.dumps(
                {
                    "phase": 10,
                    "item": "mpc_real_prices",
                    "seed": args.seed,
                    "price_meta": price_meta,
                    "methods": out["mpc"],
                    "baselines_from_main": {
                        k: out["main"][k]
                        for k in ["rbc", "adaptive_mpc", "forecast_only", "short_horizon_mpc"]
                        if k in out.get("main", {})
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print("Wrote", mpc_path)


if __name__ == "__main__":
    main()
