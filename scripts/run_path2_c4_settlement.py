#!/usr/bin/env python
"""Path-2 C4: settlement-reference sensitivity under Suite E physics.

Compares incentive_ref in {running_peak, fixed_cbl, high_4_of_5} for
Attention-MADDPG / MADDPG / DDPG across seeds. Also reports hybrid vs
price_only ranking stability under each reference (Attention only by default
for the DR-mode matrix to limit compute).

Writes results/path2/c4/*.json
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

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
    read_json,
    write_json,
)
from hybrid_dr.algorithms.checkpoints import save_agent  # noqa: E402
from hybrid_dr.training.trainer import evaluate_agent, load_config, train_rl  # noqa: E402
from hybrid_dr.utils.device import print_device_info  # noqa: E402

REFS = ["running_peak", "fixed_cbl", "high_4_of_5"]


def _cost_key(row: dict) -> float:
    if row.get("wholesale_cost") is not None:
        return float(row["wholesale_cost"])
    return float(row.get("gross_cost", row["total_cost"]))


def _metric_keys(row: dict) -> dict:
    """Keep evaluation metrics; drop identity keys already set by caller."""
    skip = {"algorithm", "seed", "incentive_ref", "dr_mode"}
    return {k: v for k, v in row.items() if k not in skip}


def build_hybrid_vs_price(
    dr_matrix: list[dict], refs: list[str], seeds: list[int]
) -> dict:
    """Pair hybrid vs price_only costs. Skips incomplete seed×ref pairs.

    Safe for mid-run incremental flushes where only a subset of price_only
    (or hybrid) cells exist yet — incomplete pairs are omitted rather than
    raising StopIteration.
    """
    hybrid_vs_price: dict = {}
    for ref in refs:
        h_wins = 0
        p_wins = 0
        paired = []
        gaps = []
        for seed in seeds:
            try:
                h = _cost_key(
                    next(
                        r
                        for r in dr_matrix
                        if r["seed"] == seed
                        and r["incentive_ref"] == ref
                        and r["dr_mode"] == "hybrid"
                    )
                )
                p = _cost_key(
                    next(
                        r
                        for r in dr_matrix
                        if r["seed"] == seed
                        and r["incentive_ref"] == ref
                        and r["dr_mode"] == "price_only"
                    )
                )
            except StopIteration:
                continue
            gap = float(h - p)
            gaps.append(gap)
            if h <= p:
                h_wins += 1
                w = "hybrid"
            else:
                p_wins += 1
                w = "price_only"
            paired.append(
                {
                    "seed": seed,
                    "hybrid": h,
                    "price_only": p,
                    "gap_hybrid_minus_price": gap,
                    "winner": w,
                }
            )
        hybrid_vs_price[ref] = {
            "hybrid_wins": h_wins,
            "price_only_wins": p_wins,
            "gap_stats": (
                boot_iqm(np.array(gaps, dtype=float))
                if gaps
                else None
            ),
            "per_seed": paired,
            "complete_pairs": len(paired),
            "expected_pairs": len(seeds),
        }
    return hybrid_vs_price


def run_dr_matrix_only(args, base: dict, seeds: list[int], refs: list[str]) -> None:
    """Train price_only Attention only; reuse hybrid cells from overnight freeze."""
    algo = args.dr_matrix_algo
    reuse_path = Path(args.reuse_hybrid_from)
    if not reuse_path.is_absolute():
        reuse_path = ROOT / reuse_path
    frozen = read_json(reuse_path)
    hybrid_cells = [
        c
        for c in frozen.get("cells", [])
        if c.get("algorithm") == algo
        and c.get("dr_mode", "hybrid") == "hybrid"
        and c.get("incentive_ref") in refs
        and c.get("seed") in seeds
    ]
    if not hybrid_cells:
        raise RuntimeError(f"No reusable hybrid {algo} cells in {reuse_path}")

    dr_matrix: list[dict] = []
    for row in hybrid_cells:
        dr_matrix.append(
            {
                "algorithm": algo,
                "seed": int(row["seed"]),
                "incentive_ref": row["incentive_ref"],
                "dr_mode": "hybrid",
                "reused_from": str(reuse_path.as_posix()),
                **_metric_keys(row),
            }
        )

    for ref in refs:
        for seed in seeds:
            cfg = copy.deepcopy(base)
            print(f"C4 DR-matrix {algo} ref={ref} mode=price_only seed={seed}")
            agent, _ = train_rl(
                algorithm=algo,
                config=cfg,
                seed=seed,
                dr_mode="price_only",
                incentive_ref=ref,
                show_progress=True,
                run_label=f"C4DR-{ref}-price_only-s{seed}",
            )
            metrics = evaluate_agent(
                agent, algo, cfg, seed=seed, dr_mode="price_only", incentive_ref=ref
            )
            dr_matrix.append(
                {
                    "algorithm": algo,
                    "seed": seed,
                    "incentive_ref": ref,
                    "dr_mode": "price_only",
                    **metrics,
                }
            )

    hybrid_vs_price = build_hybrid_vs_price(dr_matrix, refs, seeds)
    out = {
        "study": "path2_c4_dr_matrix",
        "config": args.config,
        "seeds": seeds,
        "algorithm": algo,
        "incentive_refs": refs,
        "episodes": base.get("training", {}).get("total_episodes"),
        "quick": bool(args.quick),
        "reuse_hybrid_from": str(reuse_path.as_posix()),
        "note": (
            "Hybrid Attention cells reused from overnight settlement_results.json; "
            "only price_only Attention was trained in this hardening pass."
        ),
        "dr_matrix_cells": dr_matrix,
        "hybrid_vs_price_only": hybrid_vs_price,
        "settlement_note": (
            "high_4_of_5 uses mean of top-4 of last-5 episode peaks as CBL; "
            "warm-up episodes fall back to endowment CBL until 5 prior days exist."
        ),
    }
    out_path = PATH2_DIR / "c4" / (
        "dr_matrix_quick.json" if args.quick else "dr_matrix_results.json"
    )
    write_json(out_path, out)
    print("Wrote", out_path)
    print("C4 DR-matrix complete.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase6.yaml")
    parser.add_argument("--seeds", default=DEFAULT_SEEDS_N10)
    parser.add_argument("--algorithms", default="attention_maddpg,maddpg,ddpg")
    parser.add_argument("--refs", default=",".join(REFS))
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--dr-matrix-algo",
        default="attention_maddpg",
        help="Algorithm used for hybrid vs price_only ranking matrix",
    )
    parser.add_argument("--skip-dr-matrix", action="store_true")
    parser.add_argument(
        "--dr-matrix-only",
        action="store_true",
        help="Skip 90-cell hybrid grid; train price_only and reuse hybrid freeze",
    )
    parser.add_argument(
        "--reuse-hybrid-from",
        default="results/path2/c4/settlement_results.json",
        help="Frozen settlement JSON providing hybrid Attention cells",
    )
    parser.add_argument(
        "--fix-alpha",
        type=float,
        default=None,
        help="Pin aggregator alpha (e.g. 1.0) for M3 non-degenerate tariff channel",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip hybrid cells that already exist in the partial output JSON",
    )
    parser.add_argument(
        "--aggregator-objective",
        default="default",
        choices=["default", "budget_balanced"],
        help="Aggregator learning objective (budget_balanced = Tier-2B pilot)",
    )
    args = parser.parse_args()
    ensure_dirs()
    agg_obj = str(args.aggregator_objective or "default")
    if agg_obj == "budget_balanced":
        c4_ckpt = CKPT_DIR / "c4_bb"
    elif args.fix_alpha is not None:
        c4_ckpt = CKPT_DIR / "c4_pinned"
    else:
        c4_ckpt = CKPT_DIR / "c4"
    c4_ckpt.mkdir(parents=True, exist_ok=True)

    base = load_config(ROOT / args.config)
    if args.episodes:
        base.setdefault("training", {})["total_episodes"] = args.episodes
    if args.quick:
        base.setdefault("training", {})["total_episodes"] = 15
        base.setdefault("training", {})["warmup_steps"] = 200
        base.setdefault("training", {})["eval_interval"] = 5

    seeds = parse_seeds(args.seeds)
    algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    refs = [r.strip() for r in args.refs.split(",") if r.strip()]
    fix_alpha = args.fix_alpha
    print_device_info()

    if args.dr_matrix_only:
        run_dr_matrix_only(args, base, seeds, refs)
        return

    if agg_obj == "budget_balanced":
        tag = "budget_balanced"
    elif fix_alpha is not None:
        tag = "pinned"
    else:
        tag = "logged"
    if args.quick:
        out_path = PATH2_DIR / "c4" / f"settlement_{tag}_quick.json"
    elif agg_obj == "budget_balanced":
        out_path = PATH2_DIR / "c4" / "settlement_results_budget_balanced.json"
    elif fix_alpha is not None:
        out_path = PATH2_DIR / "c4" / f"settlement_results_pinned_alpha{fix_alpha}.json"
    else:
        out_path = PATH2_DIR / "c4" / "settlement_results_logged.json"

    cells: list[dict] = []
    if args.resume and out_path.exists():
        prev = read_json(out_path)
        cells = list(prev.get("cells") or [])
        print(f"Resume: loaded {len(cells)} hybrid cells from {out_path}", flush=True)

    done = {
        (c["incentive_ref"], c["algorithm"], int(c["seed"]))
        for c in cells
    }
    total_h = len(refs) * len(algorithms) * len(seeds)
    print(f"C4 hybrid plan: {total_h} cells; done={len(done)}", flush=True)

    def _build_aggs_and_stability(cell_list: list[dict]) -> tuple[dict, dict]:
        stability = {}
        for ref in refs:
            wins = {a: 0 for a in algorithms}
            per_seed = []
            for seed in seeds:
                try:
                    costs = {
                        a: _cost_key(
                            next(
                                c
                                for c in cell_list
                                if c["algorithm"] == a
                                and c["seed"] == seed
                                and c["incentive_ref"] == ref
                            )
                        )
                        for a in algorithms
                    }
                except StopIteration:
                    continue
                winner = min(costs, key=costs.get)
                wins[winner] += 1
                per_seed.append({"seed": seed, "costs": costs, "winner": winner})
            stability[ref] = {"wins": wins, "per_seed": per_seed}

        aggregates = {}
        for ref in refs:
            for algorithm in algorithms:
                rows = [
                    c
                    for c in cell_list
                    if c["algorithm"] == algorithm and c["incentive_ref"] == ref
                ]
                if not rows:
                    continue
                costs_w = np.array([_cost_key(r) for r in rows], dtype=float)
                costs_r = np.array(
                    [float(r.get("gross_cost", r["total_cost"])) for r in rows],
                    dtype=float,
                )
                early = np.array(
                    [r.get("early_peak_kw", np.nan) for r in rows], dtype=float
                )
                peaks = np.array(
                    [r.get("peak_demand_kw", np.nan) for r in rows], dtype=float
                )
                gaming = early / np.maximum(peaks, 1e-6)
                aggregates[f"{algorithm}__{ref}"] = {
                    "cost_stats": boot_iqm(costs_w),
                    "wholesale_cost_stats": boot_iqm(costs_w),
                    "retail_cost_stats": boot_iqm(costs_r),
                    "alpha_mean": float(
                        np.mean([r.get("alpha_mean", 1.0) for r in rows])
                    ),
                    "beta_mean": float(
                        np.mean([r.get("beta_mean", 0.0) for r in rows])
                    ),
                    "early_peak_over_episode_peak_mean": float(np.nanmean(gaming)),
                    "incentive_paid_mean": float(
                        np.mean([r["incentive_paid"] for r in rows])
                    ),
                }
        return aggregates, stability

    def _flush_partial(cell_list: list[dict], dr_list: list[dict] | None = None) -> None:
        aggregates, stability = _build_aggs_and_stability(cell_list)
        dr_list = dr_list or []
        # Always persist dr_matrix_cells; hybrid_vs_price skips incomplete pairs.
        hybrid_vs_price = (
            build_hybrid_vs_price(dr_list, refs, seeds) if dr_list else {}
        )
        n_po = sum(1 for r in dr_list if r.get("dr_mode") == "price_only")
        n_hy_dr = sum(1 for r in dr_list if r.get("dr_mode") == "hybrid")
        out = {
            "study": f"path2_c4_settlement_{tag}_wholesale",
            "cost_basis_primary": "wholesale",
            "config": args.config,
            "seeds": seeds,
            "algorithms": algorithms,
            "incentive_refs": refs,
            "fix_alpha": fix_alpha,
            "aggregator_objective": agg_obj,
            "episodes": base.get("training", {}).get("total_episodes"),
            "quick": bool(args.quick),
            "cells": cell_list,
            "aggregates": aggregates,
            "ranking_stability": stability,
            "ranking_stability_wholesale": stability,
            "dr_matrix_cells": dr_list,
            "hybrid_vs_price_only": hybrid_vs_price,
            "hybrid_vs_price_only_wholesale": hybrid_vs_price,
            "progress": {
                "hybrid_done": len(cell_list),
                "hybrid_total": total_h,
                "dr_hybrid": n_hy_dr,
                "dr_price_only": n_po,
                "dr_price_only_total": len(refs) * len(seeds),
            },
            "settlement_note": (
                "high_4_of_5 uses mean of top-4 of last-5 completed-episode district peaks "
                "as CBL; until five prior evaluation days exist, endowment CBL is used "
                "(warm-up). Primary eval uses five noise-off episodes with persistent "
                "day-peak history across those episodes within a seed. Incentive paid "
                "sum_t I_t = sum_t beta_t * max(0, Pref_t - Pdist_t) is in "
                "simulator-native (kW-step)×rate units, not AUD; it is not subtracted "
                "from C^w or C^r in ranking tables."
            ),
        }
        write_json(out_path, out)
        if not args.quick and fix_alpha is None and agg_obj == "default":
            write_json(PATH2_DIR / "c4" / "settlement_results_wholesale.json", out)
        print(
            f"Flushed {len(cell_list)}/{total_h} hybrid; "
            f"dr_matrix={len(dr_list)} (price_only={n_po}) -> {out_path}",
            flush=True,
        )

    for ref in refs:
        for algorithm in algorithms:
            for seed in seeds:
                key = (ref, algorithm, seed)
                if key in done:
                    print(f"SKIP hybrid {key}", flush=True)
                    continue
                cfg = copy.deepcopy(base)
                print(
                    f"C4 train {algorithm} ref={ref} seed={seed} "
                    f"fix_alpha={fix_alpha} agg_obj={agg_obj}",
                    flush=True,
                )
                agent, _ = train_rl(
                    algorithm=algorithm,
                    config=cfg,
                    seed=seed,
                    dr_mode="hybrid",
                    incentive_ref=ref,
                    fix_alpha=fix_alpha,
                    aggregator_objective=agg_obj,
                    show_progress=True,
                    run_label=f"C4-{ref}-{algorithm}-s{seed}",
                )
                ckpt_name = f"c4__{ref}__{algorithm}__seed{seed}.pt"
                if agg_obj == "budget_balanced":
                    ckpt_name = f"c4bb__{ref}__{algorithm}__seed{seed}.pt"
                elif fix_alpha is not None:
                    ckpt_name = f"c4pin{fix_alpha}__{ref}__{algorithm}__seed{seed}.pt"
                save_agent(
                    c4_ckpt / ckpt_name,
                    agent,
                    algorithm,
                    meta={
                        "campaign": "c4",
                        "incentive_ref": ref,
                        "seed": seed,
                        "fix_alpha": fix_alpha,
                        "aggregator_objective": agg_obj,
                        "attention_critic": cfg.get("attention_critic", {}),
                    },
                )
                metrics = evaluate_agent(
                    agent,
                    algorithm,
                    cfg,
                    seed=seed,
                    dr_mode="hybrid",
                    incentive_ref=ref,
                    fix_alpha=fix_alpha,
                    aggregator_objective=agg_obj,
                )
                cells.append(
                    {
                        "algorithm": algorithm,
                        "seed": seed,
                        "incentive_ref": ref,
                        "dr_mode": "hybrid",
                        "fix_alpha": fix_alpha,
                        "aggregator_objective": agg_obj,
                        "checkpoint": ckpt_name,
                        "wholesale_cost_source": "env_episode_summary",
                        **metrics,
                    }
                )
                done.add(key)
                _flush_partial(cells)

    dr_matrix: list[dict] = []
    if not args.skip_dr_matrix:
        algo = args.dr_matrix_algo
        # Resume: keep any already-persisted DR cells (hybrid reused + price_only).
        if args.resume and out_path.exists():
            prev_dr = list((read_json(out_path).get("dr_matrix_cells") or []))
            for row in prev_dr:
                if row.get("algorithm") != algo:
                    continue
                if int(row.get("seed", -1)) not in seeds:
                    continue
                if row.get("incentive_ref") not in refs:
                    continue
                dr_matrix.append(row)
            if dr_matrix:
                print(
                    f"Resume: loaded {len(dr_matrix)} DR-matrix cells from {out_path}",
                    flush=True,
                )

        done_dr = {
            (r["incentive_ref"], r["dr_mode"], int(r["seed"]))
            for r in dr_matrix
        }

        # Reuse hybrid Attention cells already trained above when available.
        for ref in refs:
            for seed in seeds:
                key_h = (ref, "hybrid", seed)
                if key_h in done_dr:
                    continue
                try:
                    hrow = next(
                        c
                        for c in cells
                        if c["algorithm"] == algo
                        and c["seed"] == seed
                        and c["incentive_ref"] == ref
                    )
                    dr_matrix.append(
                        {
                            "algorithm": algo,
                            "seed": seed,
                            "incentive_ref": ref,
                            "dr_mode": "hybrid",
                            "fix_alpha": fix_alpha,
                            "aggregator_objective": agg_obj,
                            "reused_from": "settlement_hybrid_grid",
                            "wholesale_cost_source": "env_episode_summary",
                            **_metric_keys(hrow),
                        }
                    )
                    done_dr.add(key_h)
                except StopIteration:
                    pass
            for seed in seeds:
                key_p = (ref, "price_only", seed)
                if key_p in done_dr:
                    print(
                        f"SKIP DR price_only ref={ref} seed={seed}",
                        flush=True,
                    )
                    continue
                cfg = copy.deepcopy(base)
                print(
                    f"C4 DR-matrix {algo} ref={ref} mode=price_only seed={seed} "
                    f"fix_alpha={fix_alpha} agg_obj={agg_obj}",
                    flush=True,
                )
                agent, _ = train_rl(
                    algorithm=algo,
                    config=cfg,
                    seed=seed,
                    dr_mode="price_only",
                    incentive_ref=ref,
                    fix_alpha=fix_alpha,
                    aggregator_objective=agg_obj,
                    show_progress=True,
                    run_label=f"C4DR-{ref}-price_only-s{seed}",
                )
                metrics = evaluate_agent(
                    agent,
                    algo,
                    cfg,
                    seed=seed,
                    dr_mode="price_only",
                    incentive_ref=ref,
                    fix_alpha=fix_alpha,
                    aggregator_objective=agg_obj,
                )
                dr_matrix.append(
                    {
                        "algorithm": algo,
                        "seed": seed,
                        "incentive_ref": ref,
                        "dr_mode": "price_only",
                        "fix_alpha": fix_alpha,
                        "aggregator_objective": agg_obj,
                        "wholesale_cost_source": "env_episode_summary",
                        **metrics,
                    }
                )
                done_dr.add(key_p)
                _flush_partial(cells, dr_matrix)

    hybrid_vs_price = build_hybrid_vs_price(dr_matrix, refs, seeds) if dr_matrix else {}
    _flush_partial(cells, dr_matrix)
    if not args.quick and agg_obj == "budget_balanced":
        write_json(
            PATH2_DIR / "c4" / "dr_matrix_results_budget_balanced.json",
            {
                "study": "path2_c4_dr_matrix_budget_balanced",
                "cost_basis_primary": "wholesale",
                "aggregator_objective": agg_obj,
                "dr_matrix_cells": dr_matrix,
                "hybrid_vs_price_only": hybrid_vs_price,
            },
        )
    elif not args.quick and fix_alpha is not None:
        write_json(
            PATH2_DIR / "c4" / f"dr_matrix_results_pinned_alpha{fix_alpha}.json",
            {
                "study": f"path2_c4_dr_matrix_pinned_alpha{fix_alpha}",
                "cost_basis_primary": "wholesale",
                "fix_alpha": fix_alpha,
                "dr_matrix_cells": dr_matrix,
                "hybrid_vs_price_only": hybrid_vs_price,
            },
        )
    elif not args.quick and fix_alpha is None:
        write_json(
            PATH2_DIR / "c4" / "dr_matrix_results_wholesale.json",
            {
                "study": "path2_c4_dr_matrix_logged_wholesale",
                "cost_basis_primary": "wholesale",
                "dr_matrix_cells": dr_matrix,
                "hybrid_vs_price_only": hybrid_vs_price,
            },
        )
    print("Wrote", out_path)
    print("C4 complete.")


if __name__ == "__main__":
    main()
