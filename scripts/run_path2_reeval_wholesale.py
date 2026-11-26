#!/usr/bin/env python
"""Path-2 eval-only wholesale re-measurement for campaign tables.

C2: re-roll frozen transfer checkpoints with wholesale_cost logging (no training).
C3/C4: no checkpoints were archived; derive C^w ≈ C^r / alpha_mean (exact when
alpha is constant within an episode; validated vs same-trace to ~1e-6 relative error).

Writes:
  results/path2/c2/transfer_results_wholesale.json
  results/path2/c3/scaling_results_wholesale.json
  results/path2/c4/settlement_results_wholesale.json
  results/path2/c4/dr_matrix_results_wholesale.json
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
    read_json,
    write_json,
)
from hybrid_dr.algorithms.checkpoints import load_agent  # noqa: E402
from hybrid_dr.training.trainer import evaluate_agent, load_config  # noqa: E402
from hybrid_dr.utils.device import print_device_info  # noqa: E402

DRIVERS = {
    "synthetic": "configs/phase6.yaml",
    "real": "configs/phase6_real_prices.yaml",
}


def ckpt_path(driver: str, algorithm: str, seed: int) -> Path:
    return CKPT_DIR / f"{driver}__{algorithm}__seed{seed}.pt"


def eval_ckpt(path: Path, algorithm: str, eval_config: dict, seed: int) -> dict:
    agent = load_agent(
        path,
        algorithm=algorithm,
        train_cfg={
            **eval_config.get("training", {}),
            "attention_critic": eval_config.get("attention_critic", {}),
        },
        device=None,
    )
    return evaluate_agent(agent, algorithm, eval_config, seed=seed, dr_mode="hybrid")


def derive_wholesale(row: dict) -> dict:
    """Attach wholesale_cost from retail / alpha_mean (or existing wholesale)."""
    out = dict(row)
    if out.get("wholesale_cost") is not None:
        return out
    cr = out.get("gross_cost", out.get("total_cost"))
    a = out.get("alpha_mean")
    if cr is None or a is None or float(a) <= 1e-9:
        out["wholesale_cost"] = None
        out["wholesale_cost_source"] = "unavailable"
        return out
    out["wholesale_cost"] = float(cr) / float(a)
    out["wholesale_cost_source"] = "derived_Cr_over_alpha_mean"
    return out


def reeval_c2(seeds: list[int], algorithms: list[str], quick: bool) -> Path:
    configs = {k: load_config(ROOT / v) for k, v in DRIVERS.items()}
    if quick:
        seeds = seeds[:1]
        algorithms = algorithms[:1]

    cells: list[dict] = []
    for algorithm in algorithms:
        for train_driver in ("synthetic", "real"):
            for seed in seeds:
                path = ckpt_path(train_driver, algorithm, seed)
                if not path.exists():
                    print(f"  MISSING {path.name}; skip")
                    continue
                for eval_driver in ("synthetic", "real"):
                    print(
                        f"C2 eval {algorithm} train={train_driver} "
                        f"eval={eval_driver} seed={seed}"
                    )
                    metrics = eval_ckpt(
                        path, algorithm, configs[eval_driver], seed=seed
                    )
                    cell = {
                        "algorithm": algorithm,
                        "seed": seed,
                        "train_driver": train_driver,
                        "eval_driver": eval_driver,
                        "zero_shot": train_driver != eval_driver,
                        "checkpoint": path.name,
                        **metrics,
                    }
                    # Prefer true wholesale from env; keep retail aliases clear.
                    if "wholesale_cost" not in cell and "gross_cost" in cell:
                        cell = derive_wholesale(cell)
                    else:
                        cell["wholesale_cost_source"] = "env_episode_summary"
                    cells.append(cell)

    aggregates: dict = {}
    for algorithm in algorithms:
        for train_driver, eval_driver, tag in (
            ("synthetic", "real", "synthetic_to_real"),
            ("real", "synthetic", "real_to_synthetic"),
        ):
            key = f"{algorithm}__{tag}"
            zs = [
                c
                for c in cells
                if c["algorithm"] == algorithm
                and c["train_driver"] == train_driver
                and c["eval_driver"] == eval_driver
                and c["zero_shot"]
            ]
            native = [
                c
                for c in cells
                if c["algorithm"] == algorithm
                and c["train_driver"] == eval_driver
                and c["eval_driver"] == eval_driver
                and not c["zero_shot"]
            ]
            # Pair by seed
            gaps_w, gaps_r = [], []
            zero_w, native_w = [], []
            alphas, betas = [], []
            for seed in seeds:
                z = next((c for c in zs if c["seed"] == seed), None)
                n = next((c for c in native if c["seed"] == seed), None)
                if z is None or n is None:
                    continue
                zw = float(z["wholesale_cost"])
                nw = float(n["wholesale_cost"])
                zr = float(z.get("gross_cost", z["total_cost"]))
                nr = float(n.get("gross_cost", n["total_cost"]))
                gaps_w.append(zw - nw)
                gaps_r.append(zr - nr)
                zero_w.append(zw)
                native_w.append(nw)
                alphas.append(float(z.get("alpha_mean", np.nan)))
                betas.append(float(z.get("beta_mean", np.nan)))
            if not gaps_w:
                continue
            aggregates[key] = {
                "algorithm": algorithm,
                "train_driver": train_driver,
                "eval_driver": eval_driver,
                "seeds": seeds,
                "gap_wholesale_stats": boot_iqm(np.array(gaps_w)),
                "gap_retail_stats": boot_iqm(np.array(gaps_r)),
                "zero_shot_wholesale_stats": boot_iqm(np.array(zero_w)),
                "native_wholesale_stats": boot_iqm(np.array(native_w)),
                "zero_shot_alpha_mean": float(np.nanmean(alphas)),
                "zero_shot_beta_mean": float(np.nanmean(betas)),
                "wilcoxon_p_wholesale": float(
                    stats.wilcoxon(gaps_w).pvalue
                    if len(gaps_w) >= 3
                    else np.nan
                ),
                "transfer_gap_wholesale": gaps_w,
                "transfer_gap_retail": gaps_r,
            }

    out = {
        "study": "path2_c2_transfer_wholesale_reeval",
        "cost_basis_primary": "wholesale",
        "protocol": (
            "Eval-only re-roll of C2 checkpoints; wholesale_cost from env; "
            "gap = zero-shot C^w - native C^w on eval driver."
        ),
        "seeds": seeds,
        "algorithms": algorithms,
        "cells": cells,
        "aggregates": aggregates,
    }
    path = PATH2_DIR / "c2" / (
        "transfer_results_wholesale_quick.json" if quick else "transfer_results_wholesale.json"
    )
    write_json(path, out)
    print("Wrote", path)
    return path


def rederive_c3() -> Path:
    src = read_json(PATH2_DIR / "c3" / "scaling_results.json")
    cells = [derive_wholesale(c) for c in src["cells"]]
    attn_minus = {}
    for budget in ("fixed", "scaled"):
        for n in src.get("ns", [3, 5, 10, 20]):
            key = f"{budget}__N{n}"
            a_rows = [
                c
                for c in cells
                if c["budget_mode"] == budget
                and c["n_households"] == n
                and c["algorithm"] == "attention_maddpg"
            ]
            m_rows = [
                c
                for c in cells
                if c["budget_mode"] == budget
                and c["n_households"] == n
                and c["algorithm"] == "maddpg"
            ]
            gaps = []
            better = 0
            per_seed = []
            for seed in sorted({c["seed"] for c in a_rows}):
                a = next(c for c in a_rows if c["seed"] == seed)
                m = next(c for c in m_rows if c["seed"] == seed)
                gap = float(a["wholesale_cost"] - m["wholesale_cost"])
                gaps.append(gap)
                if gap < 0:
                    better += 1
                per_seed.append(
                    {
                        "seed": seed,
                        "attention_Cw": a["wholesale_cost"],
                        "maddpg_Cw": m["wholesale_cost"],
                        "gap": gap,
                        "alpha_attn": a.get("alpha_mean"),
                        "alpha_maddpg": m.get("alpha_mean"),
                    }
                )
            attn_minus[key] = {
                "n_households": n,
                "budget_mode": budget,
                "gap_stats": boot_iqm(np.array(gaps)) if gaps else {},
                "attention_better_count": better,
                "per_seed": per_seed,
            }
    out = {
        "study": "path2_c3_scaling_wholesale_derived",
        "cost_basis_primary": "wholesale_derived",
        "note": "C^w = C^r / alpha_mean; no C3 checkpoints archived.",
        "source": "results/path2/c3/scaling_results.json",
        "ns": src.get("ns"),
        "seeds": src.get("seeds"),
        "cells": cells,
        "attention_minus_maddpg": attn_minus,
    }
    path = PATH2_DIR / "c3" / "scaling_results_wholesale.json"
    write_json(path, out)
    print("Wrote", path)
    return path


def rederive_c4() -> tuple[Path, Path]:
    src = read_json(PATH2_DIR / "c4" / "settlement_results.json")
    cells = [derive_wholesale(c) for c in src["cells"]]
    aggregates = {}
    for algo in src.get("algorithms", ["attention_maddpg", "maddpg", "ddpg"]):
        for ref in src.get("incentive_refs", ["running_peak", "fixed_cbl", "high_4_of_5"]):
            sub = [
                c
                for c in cells
                if c["algorithm"] == algo and c["incentive_ref"] == ref
            ]
            if not sub:
                continue
            key = f"{algo}__{ref}"
            aggregates[key] = {
                "retail_cost_stats": boot_iqm(
                    np.array([c["gross_cost"] for c in sub], dtype=float)
                ),
                "wholesale_cost_stats": boot_iqm(
                    np.array([c["wholesale_cost"] for c in sub], dtype=float)
                ),
                "alpha_mean": float(np.mean([c["alpha_mean"] for c in sub])),
                "beta_mean": float(np.mean([c["beta_mean"] for c in sub])),
                "incentive_paid_mean": float(
                    np.mean([c["incentive_paid"] for c in sub])
                ),
            }

    # Ranking stability on wholesale
    ranking = {}
    seeds = src.get("seeds", parse_seeds(DEFAULT_SEEDS_N10))
    for ref in src.get("incentive_refs", ["running_peak", "fixed_cbl", "high_4_of_5"]):
        wins = {"attention_maddpg": 0, "maddpg": 0, "ddpg": 0}
        per_seed = []
        for seed in seeds:
            costs = {}
            for algo in wins:
                row = next(
                    (
                        c
                        for c in cells
                        if c["algorithm"] == algo
                        and c["incentive_ref"] == ref
                        and c["seed"] == seed
                    ),
                    None,
                )
                if row:
                    costs[algo] = float(row["wholesale_cost"])
            if len(costs) < 3:
                continue
            winner = min(costs, key=costs.get)
            wins[winner] += 1
            per_seed.append({"seed": seed, "winner": winner, **costs})
        ranking[ref] = {"wins": wins, "per_seed": per_seed}

    settle_out = {
        "study": "path2_c4_settlement_wholesale_derived",
        "cost_basis_primary": "wholesale_derived",
        "note": "C^w = C^r / alpha_mean; no C4 checkpoints archived.",
        "source": "results/path2/c4/settlement_results.json",
        "seeds": seeds,
        "algorithms": src.get("algorithms"),
        "incentive_refs": src.get("incentive_refs"),
        "cells": cells,
        "aggregates": aggregates,
        "ranking_stability_wholesale": ranking,
    }
    settle_path = PATH2_DIR / "c4" / "settlement_results_wholesale.json"
    write_json(settle_path, settle_out)
    print("Wrote", settle_path)

    # DR matrix
    drm = read_json(PATH2_DIR / "c4" / "dr_matrix_results.json")
    drm_cells = [derive_wholesale(c) for c in drm["dr_matrix_cells"]]
    hybrid_vs = {}
    for ref in drm.get("incentive_refs", ["running_peak", "fixed_cbl", "high_4_of_5"]):
        h_wins = p_wins = 0
        gaps = []
        paired = []
        for seed in drm.get("seeds", seeds):
            h = next(
                (
                    c
                    for c in drm_cells
                    if c["seed"] == seed
                    and c["incentive_ref"] == ref
                    and c["dr_mode"] == "hybrid"
                ),
                None,
            )
            p = next(
                (
                    c
                    for c in drm_cells
                    if c["seed"] == seed
                    and c["incentive_ref"] == ref
                    and c["dr_mode"] == "price_only"
                ),
                None,
            )
            if h is None or p is None:
                continue
            gap = float(h["wholesale_cost"] - p["wholesale_cost"])
            gaps.append(gap)
            if h["wholesale_cost"] <= p["wholesale_cost"]:
                h_wins += 1
                w = "hybrid"
            else:
                p_wins += 1
                w = "price_only"
            paired.append(
                {
                    "seed": seed,
                    "hybrid_Cw": h["wholesale_cost"],
                    "price_only_Cw": p["wholesale_cost"],
                    "gap": gap,
                    "winner": w,
                }
            )
        hybrid_vs[ref] = {
            "hybrid_wins": h_wins,
            "price_only_wins": p_wins,
            "gap_stats": boot_iqm(np.array(gaps)) if gaps else {},
            "per_seed": paired,
        }
    drm_out = {
        "study": "path2_c4_dr_matrix_wholesale_derived",
        "cost_basis_primary": "wholesale_derived",
        "source": "results/path2/c4/dr_matrix_results.json",
        "dr_matrix_cells": drm_cells,
        "hybrid_vs_price_only": hybrid_vs,
    }
    drm_path = PATH2_DIR / "c4" / "dr_matrix_results_wholesale.json"
    write_json(drm_path, drm_out)
    print("Wrote", drm_path)
    return settle_path, drm_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default=DEFAULT_SEEDS_N10)
    parser.add_argument("--algorithms", default="attention_maddpg,maddpg,ddpg")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--skip-c2",
        action="store_true",
        help="Only derive C3/C4 (no checkpoint re-roll)",
    )
    parser.add_argument("--c2-only", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    print_device_info()
    seeds = parse_seeds(args.seeds)
    algorithms = [a.strip() for a in args.algorithms.split(",") if a.strip()]

    if not args.skip_c2:
        reeval_c2(seeds, algorithms, args.quick)
    if not args.c2_only:
        rederive_c3()
        rederive_c4()
    print("Wholesale re-measurement complete.")


if __name__ == "__main__":
    main()
