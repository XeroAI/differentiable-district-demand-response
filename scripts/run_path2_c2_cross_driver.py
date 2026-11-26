#!/usr/bin/env python
"""Path-2 C2: zero-shot cross-driver transfer (synthetic <-> real NSW1).

Trains Attention-MADDPG / MADDPG / DDPG, saves checkpoints, evaluates
native and zero-shot transfer without fine-tuning.

Writes results/path2/c2/*.json and results/path2/checkpoints/*.pt
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from path2_common import (  # noqa: E402
    CKPT_DIR,
    DEFAULT_SEEDS_N10,
    PATH2_DIR,
    boot_iqm,
    ensure_dirs,
    parse_seeds,
    write_json,
)
from hybrid_dr.algorithms.checkpoints import load_agent, save_agent  # noqa: E402
from hybrid_dr.training.trainer import evaluate_agent, load_config, train_rl  # noqa: E402
from hybrid_dr.utils.device import print_device_info  # noqa: E402


DRIVERS = {
    "synthetic": "configs/phase6.yaml",
    "real": "configs/phase6_real_prices.yaml",
}


def ckpt_path(driver: str, algorithm: str, seed: int) -> Path:
    return CKPT_DIR / f"{driver}__{algorithm}__seed{seed}.pt"


def train_and_save(algorithm: str, driver: str, seed: int, config: dict, force: bool) -> Path:
    path = ckpt_path(driver, algorithm, seed)
    if path.exists() and not force:
        print(f"  skip train (exists): {path.name}")
        return path
    print(f"  train {algorithm} on {driver} seed={seed}")
    agent, _ = train_rl(
        algorithm=algorithm,
        config=config,
        seed=seed,
        dr_mode="hybrid",
        show_progress=True,
        run_label=f"C2-{driver}-{algorithm}-s{seed}",
    )
    meta = {
        "driver": driver,
        "seed": seed,
        "config": DRIVERS[driver],
        "attention_critic": config.get("attention_critic", {}),
        "physics_version": config.get("environment", {}).get("physics_version"),
    }
    save_agent(path, agent, algorithm, meta=meta)
    print(f"  saved {path}")
    return path


def eval_ckpt(path: Path, algorithm: str, eval_config: dict, seed: int) -> dict:
    agent = load_agent(
        path,
        algorithm=algorithm,
        train_cfg={**eval_config.get("training", {}), "attention_critic": eval_config.get("attention_critic", {})},
        device=None,
    )
    return evaluate_agent(agent, algorithm, eval_config, seed=seed, dr_mode="hybrid")


def summarize_metric(rows: list[dict], key: str = "total_cost") -> dict:
    xs = np.array([r[key] for r in rows if key in r], dtype=float)
    if len(xs) == 0:
        return {}
    out = boot_iqm(xs)
    out["values"] = xs.tolist()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default=DEFAULT_SEEDS_N10)
    parser.add_argument("--algorithms", default="attention_maddpg,maddpg,ddpg")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--train-drivers",
        default="synthetic,real",
        help="Comma list: synthetic and/or real",
    )
    args = parser.parse_args()
    ensure_dirs()
    seeds = parse_seeds(args.seeds)
    algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    train_drivers = [d.strip() for d in args.train_drivers.split(",") if d.strip()]
    print_device_info()

    configs = {k: load_config(ROOT / v) for k, v in DRIVERS.items()}
    for cfg in configs.values():
        if args.episodes:
            cfg.setdefault("training", {})["total_episodes"] = args.episodes
        if args.quick:
            cfg.setdefault("training", {})["total_episodes"] = 15
            cfg.setdefault("training", {})["warmup_steps"] = 200
            cfg.setdefault("training", {})["eval_interval"] = 5

    # --- Train ---
    if not args.eval_only:
        for driver in train_drivers:
            for algorithm in algorithms:
                for seed in seeds:
                    train_and_save(
                        algorithm, driver, seed, copy.deepcopy(configs[driver]), args.force_retrain
                    )

    if args.train_only:
        print("C2 train-only done.")
        return

    # --- Evaluate native + zero-shot ---
    # Directions: train_synthetic->eval_real, train_real->eval_synthetic, plus natives.
    cells = []
    for train_driver in ("synthetic", "real"):
        for eval_driver in ("synthetic", "real"):
            for algorithm in algorithms:
                for seed in seeds:
                    path = ckpt_path(train_driver, algorithm, seed)
                    if not path.exists():
                        print(f"  missing ckpt {path.name}; skip")
                        continue
                    print(
                        f"  eval {algorithm} seed={seed} "
                        f"train={train_driver} -> eval={eval_driver}"
                    )
                    metrics = eval_ckpt(path, algorithm, configs[eval_driver], seed)
                    cells.append(
                        {
                            "algorithm": algorithm,
                            "seed": seed,
                            "train_driver": train_driver,
                            "eval_driver": eval_driver,
                            "zero_shot": train_driver != eval_driver,
                            "checkpoint": path.name,
                            **{k: metrics[k] for k in metrics},
                        }
                    )

    # Aggregate transfer gaps (paired by seed+algorithm).
    aggregates = {}
    for algorithm in algorithms:
        for train_driver, eval_driver in (("synthetic", "real"), ("real", "synthetic")):
            native_key_train = train_driver
            native_key_eval = eval_driver
            # gap = zero-shot cost on eval_driver - native cost on eval_driver
            zs = {
                r["seed"]: r
                for r in cells
                if r["algorithm"] == algorithm
                and r["train_driver"] == train_driver
                and r["eval_driver"] == eval_driver
            }
            nat = {
                r["seed"]: r
                for r in cells
                if r["algorithm"] == algorithm
                and r["train_driver"] == eval_driver
                and r["eval_driver"] == eval_driver
            }
            common = sorted(set(zs) & set(nat))
            gaps = [zs[s]["total_cost"] - nat[s]["total_cost"] for s in common]
            zs_costs = [zs[s]["total_cost"] for s in common]
            nat_costs = [nat[s]["total_cost"] for s in common]
            wil = None
            if len(gaps) >= 3:
                try:
                    wil = float(stats.wilcoxon(zs_costs, nat_costs).pvalue)
                except ValueError:
                    wil = None
            key = f"{algorithm}__{train_driver}_to_{eval_driver}"
            aggregates[key] = {
                "algorithm": algorithm,
                "train_driver": train_driver,
                "eval_driver": eval_driver,
                "seeds": common,
                "zero_shot_costs": zs_costs,
                "native_costs": nat_costs,
                "transfer_gap": gaps,
                "zero_shot_stats": boot_iqm(np.array(zs_costs)) if zs_costs else {},
                "native_stats": boot_iqm(np.array(nat_costs)) if nat_costs else {},
                "gap_stats": boot_iqm(np.array(gaps)) if gaps else {},
                "wilcoxon_p_zero_vs_native": wil,
            }

    out = {
        "study": "path2_c2_cross_driver_transfer",
        "seeds": seeds,
        "algorithms": algorithms,
        "episodes": configs["synthetic"].get("training", {}).get("total_episodes"),
        "quick": bool(args.quick),
        "cells": cells,
        "aggregates": aggregates,
        "protocol": {
            "zero_shot": "freeze weights; no fine-tune; noise_scale=0 at eval",
            "synthetic_config": DRIVERS["synthetic"],
            "real_config": DRIVERS["real"],
        },
    }
    out_path = PATH2_DIR / "c2" / ("transfer_quick.json" if args.quick else "transfer_results.json")
    write_json(out_path, out)
    print("Wrote", out_path)
    print("C2 complete.")


if __name__ == "__main__":
    main()
