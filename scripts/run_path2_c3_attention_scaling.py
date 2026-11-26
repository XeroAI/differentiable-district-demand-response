#!/usr/bin/env python
"""Path-2 C3: attention scaling crossover on the custom simulator.

Scales num_households on configs/phase6.yaml (corrected physics, synthetic driver).
Compares attention_maddpg vs maddpg at matched episode budgets.

Writes results/path2/c3/*.json and checkpoints under results/path2/checkpoints/c3/.
Supports --resume to skip cells that already have a checkpoint + cell row.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from path2_common import CKPT_DIR, PATH2_DIR, boot_iqm, ensure_dirs, parse_seeds, write_json  # noqa: E402
from hybrid_dr.algorithms.checkpoints import load_agent, save_agent  # noqa: E402
from hybrid_dr.training.trainer import evaluate_agent, load_config, train_rl  # noqa: E402
from hybrid_dr.utils.device import print_device_info  # noqa: E402


def _cost_key(row: dict) -> float:
    """Primary ranking/gap cost: logged wholesale when present."""
    if row.get("wholesale_cost") is not None:
        return float(row["wholesale_cost"])
    return float(row.get("gross_cost", row["total_cost"]))


def _cell_key(budget: str, n: int, algorithm: str, seed: int) -> str:
    return f"{budget}|N{n}|{algorithm}|s{seed}"


def _recompute_gaps(cells: list[dict], budgets: list[str], ns: list[int], seeds: list[int]) -> dict:
    gaps = {}
    for budget in budgets:
        for n in ns:
            per_seed = []
            for seed in seeds:
                try:
                    a_row = next(
                        c
                        for c in cells
                        if c["n_households"] == n
                        and c["budget_mode"] == budget
                        and c["seed"] == seed
                        and c["algorithm"] == "attention_maddpg"
                    )
                    m_row = next(
                        c
                        for c in cells
                        if c["n_households"] == n
                        and c["budget_mode"] == budget
                        and c["seed"] == seed
                        and c["algorithm"] == "maddpg"
                    )
                    a = _cost_key(a_row)
                    m = _cost_key(m_row)
                except StopIteration:
                    continue
                per_seed.append({"seed": seed, "attention": a, "maddpg": m, "gap": a - m})
            gap_vals = [p["gap"] for p in per_seed]
            gaps[f"{budget}__N{n}"] = {
                "n_households": n,
                "budget_mode": budget,
                "per_seed": per_seed,
                "gap_stats": boot_iqm(np.array(gap_vals)) if gap_vals else {},
                "attention_better_count": int(sum(1 for g in gap_vals if g < 0)),
            }
    return gaps


def _flush(out_path: Path, out: dict, quick: bool) -> None:
    write_json(out_path, out)
    if not quick:
        write_json(PATH2_DIR / "c3" / "scaling_results_wholesale.json", out)
    print(f"Flushed {len(out['cells'])} cells -> {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase6.yaml")
    parser.add_argument("--ns", default="3,5,10,20")
    parser.add_argument("--seeds", default="42,7,123,11,22")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--budget",
        choices=["fixed", "scaled", "both"],
        default="both",
        help="fixed: same episodes for all N; scaled: episodes *= N/N0",
    )
    parser.add_argument("--base-n", type=int, default=5, help="N0 for scaled budget")
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        default=True,
        help="Save per-cell checkpoints under results/path2/checkpoints/c3/",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cells that already have a checkpoint and a row in the partial JSON",
    )
    args = parser.parse_args()
    ensure_dirs()
    c3_ckpt = CKPT_DIR / "c3"
    c3_ckpt.mkdir(parents=True, exist_ok=True)
    (PATH2_DIR / "logs").mkdir(parents=True, exist_ok=True)

    base = load_config(ROOT / args.config)
    base_eps = int(base.get("training", {}).get("total_episodes", 200))
    if args.episodes:
        base_eps = args.episodes
    if args.quick:
        base_eps = 15
        base.setdefault("training", {})["warmup_steps"] = 200
        base.setdefault("training", {})["eval_interval"] = 5

    ns = [int(x) for x in args.ns.split(",") if x.strip()]
    seeds = parse_seeds(args.seeds)
    budgets = ["fixed", "scaled"] if args.budget == "both" else [args.budget]
    print_device_info()

    out_path = PATH2_DIR / "c3" / (
        "scaling_results_logged_quick.json" if args.quick else "scaling_results_logged.json"
    )
    cells: list[dict] = []
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        cells = list(prev.get("cells") or [])
        print(f"Resume: loaded {len(cells)} cells from {out_path}", flush=True)

    done = {
        _cell_key(c["budget_mode"], int(c["n_households"]), c["algorithm"], int(c["seed"]))
        for c in cells
    }

    total = len(budgets) * len(ns) * 2 * len(seeds)
    done_n = len(done)
    print(f"C3 plan: {total} cells; already done={done_n}", flush=True)

    for budget in budgets:
        for n in ns:
            if budget == "fixed":
                eps = base_eps
            else:
                eps = max(15, int(round(base_eps * (n / float(args.base_n)))))
            for algorithm in ("attention_maddpg", "maddpg"):
                for seed in seeds:
                    key = _cell_key(budget, n, algorithm, seed)
                    ckpt_name = f"c3__{budget}__N{n}__{algorithm}__seed{seed}.pt"
                    ckpt_path = c3_ckpt / ckpt_name
                    if key in done:
                        print(f"SKIP {key}", flush=True)
                        continue

                    cfg = copy.deepcopy(base)
                    cfg.setdefault("environment", {})["num_households"] = n
                    cfg["environment"]["max_grid_import_kw"] = float(50.0 * (n / 5.0))
                    cfg.setdefault("training", {})["total_episodes"] = eps
                    if args.quick:
                        cfg["training"]["warmup_steps"] = 200
                        cfg["training"]["eval_interval"] = 5

                    history: list = []
                    if args.resume and ckpt_path.exists():
                        print(f"REEVAL from ckpt {ckpt_name}", flush=True)
                        agent = load_agent(ckpt_path, algorithm)
                    else:
                        print(
                            f"TRAIN [{done_n + 1}/{total}] {algorithm} N={n} "
                            f"budget={budget} eps={eps} seed={seed}",
                            flush=True,
                        )
                        agent, history = train_rl(
                            algorithm=algorithm,
                            config=cfg,
                            seed=seed,
                            dr_mode="hybrid",
                            show_progress=True,
                            run_label=f"C3-N{n}-{budget}-{algorithm}-s{seed}",
                        )
                        if args.save_checkpoints:
                            save_agent(
                                ckpt_path,
                                agent,
                                algorithm,
                                meta={
                                    "campaign": "c3",
                                    "n_households": n,
                                    "budget_mode": budget,
                                    "seed": seed,
                                    "attention_critic": cfg.get("attention_critic", {}),
                                },
                            )
                            print(f"Saved {ckpt_path}", flush=True)

                    metrics = evaluate_agent(
                        agent, algorithm, cfg, seed=seed, dr_mode="hybrid"
                    )
                    cell = {
                        "algorithm": algorithm,
                        "n_households": n,
                        "budget_mode": budget,
                        "episodes": eps,
                        "seed": seed,
                        "A_tokens": n + 1,
                        "checkpoint": ckpt_name if args.save_checkpoints else None,
                        "wholesale_cost_source": "env_episode_summary",
                        **metrics,
                        "history_len": len(history),
                    }
                    # Keep a light learning-curve stub (episode costs) when available.
                    if history:
                        costs = []
                        for h in history:
                            if isinstance(h, dict) and "cost" in h:
                                costs.append(float(h["cost"]))
                            elif isinstance(h, dict) and "total_cost" in h:
                                costs.append(float(h["total_cost"]))
                        if costs:
                            cell["train_cost_curve"] = costs[:: max(1, len(costs) // 40)]
                    cells.append(cell)
                    done.add(key)
                    done_n += 1

                    out = {
                        "study": "path2_c3_attention_scaling_logged_wholesale",
                        "cost_basis_primary": "wholesale",
                        "config": args.config,
                        "note": (
                            "Scales custom-simulator households under phase6 physics. "
                            "Gaps use logged wholesale_cost from env episode summaries; "
                            "checkpoints saved under results/path2/checkpoints/c3/."
                        ),
                        "ns": ns,
                        "seeds": seeds,
                        "budgets": budgets,
                        "base_episodes": base_eps,
                        "quick": bool(args.quick),
                        "cells": cells,
                        "attention_minus_maddpg": _recompute_gaps(cells, budgets, ns, seeds),
                        "progress": {"done": done_n, "total": total},
                    }
                    _flush(out_path, out, bool(args.quick))

    out = {
        "study": "path2_c3_attention_scaling_logged_wholesale",
        "cost_basis_primary": "wholesale",
        "config": args.config,
        "note": (
            "Scales custom-simulator households under phase6 physics. "
            "Gaps use logged wholesale_cost from env episode summaries; "
            "checkpoints saved under results/path2/checkpoints/c3/."
        ),
        "ns": ns,
        "seeds": seeds,
        "budgets": budgets,
        "base_episodes": base_eps,
        "quick": bool(args.quick),
        "cells": cells,
        "attention_minus_maddpg": _recompute_gaps(cells, budgets, ns, seeds),
        "progress": {"done": len(cells), "total": total},
    }
    _flush(out_path, out, bool(args.quick))
    print("C3 complete.", flush=True)


if __name__ == "__main__":
    main()
