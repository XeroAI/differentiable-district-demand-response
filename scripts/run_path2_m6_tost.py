#!/usr/bin/env python
"""Path-2 M6: TOST equivalence tests and settlement CIs on archived/logged JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from path2_common import PATH2_DIR, boot_iqm, write_json  # noqa: E402


def tost(x: np.ndarray, low: float, high: float) -> dict:
    """Two one-sided tests for equivalence of mean(x) to 0 within [low, high]."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    # H0: mean <= low  vs mean > low ; and mean >= high vs mean < high
    if n < 3 or not np.isfinite(se) or se <= 0:
        return {
            "mean": mean,
            "n": n,
            "margin_low": low,
            "margin_high": high,
            "p_lower": np.nan,
            "p_upper": np.nan,
            "equivalent": False,
        }
    t_low = (mean - low) / se
    t_high = (mean - high) / se
    p_lower = float(1.0 - stats.t.cdf(t_low, df=n - 1))  # reject mean<=low
    p_upper = float(stats.t.cdf(t_high, df=n - 1))  # reject mean>=high
    return {
        "mean": mean,
        "n": n,
        "se": se,
        "margin_low": low,
        "margin_high": high,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "equivalent": bool(p_lower < 0.05 and p_upper < 0.05),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--margin-frac",
        type=float,
        default=0.01,
        help="Equivalence margin as fraction of reference daily Cw (~83)",
    )
    parser.add_argument("--ref-cw", type=float, default=83.0)
    args = parser.parse_args()
    margin = args.margin_frac * args.ref_cw
    low, high = -margin, margin

    out: dict = {
        "study": "path2_m6_tost_and_cis",
        "margin_abs": margin,
        "margin_frac": args.margin_frac,
        "ref_cw": args.ref_cw,
    }

    # Transfer gaps (wholesale)
    c2 = json.loads(
        (PATH2_DIR / "c2" / "transfer_results_wholesale.json").read_text(encoding="utf-8")
    )
    transfer = {}
    for key, ag in c2["aggregates"].items():
        gaps = np.array(ag.get("transfer_gap_wholesale", []), dtype=float)
        if gaps.size == 0:
            continue
        transfer[key] = {
            "iqm_ci": ag["gap_wholesale_stats"],
            "tost": tost(gaps, low, high),
            "wilcoxon_p": ag.get("wilcoxon_p_wholesale"),
        }
    out["transfer"] = transfer

    # Settlement CIs on wholesale if present
    settle_path = PATH2_DIR / "c4" / "settlement_results_wholesale.json"
    if settle_path.exists():
        c4 = json.loads(settle_path.read_text(encoding="utf-8"))
        settle = {}
        for key, ag in c4.get("aggregates", {}).items():
            ws = ag.get("wholesale_cost_stats") or ag.get("cost_stats")
            settle[key] = {
                "wholesale_iqm_ci": ws,
                "alpha_mean": ag.get("alpha_mean"),
                "beta_mean": ag.get("beta_mean"),
                "incentive_paid_mean": ag.get("incentive_paid_mean"),
            }
        # DR matrix TOST
        drm = c4.get("hybrid_vs_price_only") or {}
        drm_path = PATH2_DIR / "c4" / "dr_matrix_results_wholesale.json"
        if drm_path.exists():
            drm = json.loads(drm_path.read_text(encoding="utf-8")).get(
                "hybrid_vs_price_only", drm
            )
        drm_tost = {}
        for ref, v in drm.items():
            gaps = np.array([p["gap"] for p in v.get("per_seed", [])], dtype=float)
            if gaps.size == 0 and "gap_stats" in v:
                continue
            drm_tost[ref] = {
                "gap_stats": v.get("gap_stats"),
                "tost": tost(gaps, low, high) if gaps.size else {},
                "hybrid_wins": v.get("hybrid_wins"),
                "price_only_wins": v.get("price_only_wins"),
            }
        out["settlement"] = settle
        out["dr_matrix_tost"] = drm_tost

    # Scaling gaps TOST
    c3_path = PATH2_DIR / "c3" / "scaling_results_wholesale.json"
    if c3_path.exists():
        c3 = json.loads(c3_path.read_text(encoding="utf-8"))
        scaling = {}
        for key, v in c3.get("attention_minus_maddpg", {}).items():
            gaps = np.array([p["gap"] for p in v.get("per_seed", [])], dtype=float)
            scaling[key] = {
                "gap_stats": v.get("gap_stats"),
                "tost": tost(gaps, low, high) if gaps.size else {},
                "attention_better_count": v.get("attention_better_count"),
            }
        out["scaling"] = scaling

    path = PATH2_DIR / "stats" / "tost_equivalence.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, out)
    print("Wrote", path)
    for k, v in transfer.items():
        t = v["tost"]
        print(
            f"{k}: mean={t['mean']:.3f} equiv={t['equivalent']} "
            f"pL={t['p_lower']:.3f} pU={t['p_upper']:.3f}"
        )


if __name__ == "__main__":
    main()
