#!/usr/bin/env python
"""Phase 5 M5: IQM / bootstrap / Wilcoxon from frozen Suite C (n=5).

Honest scope: does NOT raise the seed budget to 10. Reports descriptive
statistics and notes that n=5 cannot meet a reviewer n>=10 inferential bar.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def iqm(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n < 4:
        return float(np.mean(x))
    lo = n // 4
    hi = n - lo
    return float(np.mean(x[lo:hi]))


def stratified_bootstrap_ci(
    x: np.ndarray, n_boot: int = 5000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    stats_boot = []
    for _ in range(n_boot):
        sample = rng.choice(x, size=len(x), replace=True)
        stats_boot.append(iqm(sample))
    lo, hi = np.quantile(stats_boot, [alpha / 2, 1 - alpha / 2])
    return {
        "iqm": iqm(x),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "std": float(np.std(x)),
        "iqm_boot_lo": float(lo),
        "iqm_boot_hi": float(hi),
        "n_boot": n_boot,
    }


def performance_profile(costs: dict[str, np.ndarray], taus: np.ndarray) -> dict[str, list[float]]:
    methods = list(costs.keys())
    best = np.min(np.vstack([costs[m] for m in methods]), axis=0)
    out = {}
    for m in methods:
        ratios = costs[m] / np.maximum(best, 1e-9)
        out[m] = [float(np.mean(ratios <= t)) for t in taus]
    return out


def main() -> None:
    suite_c = json.loads((ROOT / "results" / "marl_vs_ddpg_seeds.json").read_text(encoding="utf-8"))
    phase4 = json.loads((ROOT / "results" / "phase4_checkpoint_protocol.json").read_text(encoding="utf-8"))

    attn, ddpg, seeds = [], [], []
    for row in suite_c["seeds"]:
        seeds.append(int(row["seed"]))
        attn.append(float(row["attention_maddpg"]["total_cost"]))
        ddpg.append(float(row["ddpg"]["total_cost"]))
    attn_a = np.array(attn, dtype=float)
    ddpg_a = np.array(ddpg, dtype=float)

    attn_fk, ddpg_fk = [], []
    for row in phase4["suite_c_marl_ddpg"]["seeds"]:
        attn_fk.append(float(row["attention_maddpg"]["from_history"]["total_cost_final_k_mean"]))
        ddpg_fk.append(float(row["ddpg"]["from_history"]["total_cost_final_k_mean"]))

    wilcoxon_post = stats.wilcoxon(attn_a, ddpg_a, alternative="two-sided")
    wins_attn = int(np.sum(attn_a < ddpg_a))
    wins_ddpg = int(np.sum(ddpg_a < attn_a))

    taus = np.array([1.0, 1.25, 1.5, 2.0, 3.0])
    profiles = performance_profile({"attention_maddpg": attn_a, "ddpg": ddpg_a}, taus)

    w_fk = stats.wilcoxon(attn_fk, ddpg_fk, alternative="two-sided")

    out = {
        "phase": 5,
        "item": "M5",
        "note": (
            "Descriptive IQM/bootstrap/Wilcoxon on frozen Suite C (n=5). "
            "Does not satisfy reviewer request for n>=10 seeds."
        ),
        "seeds": seeds,
        "post_train_eval": {
            "attention_maddpg": stratified_bootstrap_ci(attn_a, seed=42),
            "ddpg": stratified_bootstrap_ci(ddpg_a, seed=43),
            "per_seed_costs": {"attention_maddpg": attn, "ddpg": ddpg},
            "wins": {"attention_maddpg": wins_attn, "ddpg": wins_ddpg},
            "wilcoxon_signed_rank": {
                "statistic": float(wilcoxon_post.statistic),
                "pvalue": float(wilcoxon_post.pvalue),
                "note": "Underpowered at n=5; do not treat as confirmatory.",
            },
        },
        "final_k": {
            "attention_maddpg": stratified_bootstrap_ci(np.array(attn_fk), seed=44),
            "ddpg": stratified_bootstrap_ci(np.array(ddpg_fk), seed=45),
            "per_seed_costs": {"attention_maddpg": attn_fk, "ddpg": ddpg_fk},
            "wins": {
                "attention_maddpg": int(np.sum(np.array(attn_fk) < np.array(ddpg_fk))),
                "ddpg": int(np.sum(np.array(ddpg_fk) < np.array(attn_fk))),
            },
            "wilcoxon_signed_rank": {
                "statistic": float(w_fk.statistic),
                "pvalue": float(w_fk.pvalue),
            },
        },
        "performance_profile_tau": taus.tolist(),
        "performance_profile": profiles,
        "madpg_comparison": (
            "Suite C has no paired MADDPG seeds; Wilcoxon vs MADDPG not available "
            "without new runs. Suite B attention on/off is single-seed only."
        ),
    }

    path = ROOT / "results" / "phase5_suite_c_stats.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", path)
    pe = out["post_train_eval"]
    print(
        f"Post-train IQM Attn {pe['attention_maddpg']['iqm']:.2f} "
        f"[{pe['attention_maddpg']['iqm_boot_lo']:.2f},{pe['attention_maddpg']['iqm_boot_hi']:.2f}] "
        f"DDPG {pe['ddpg']['iqm']:.2f} "
        f"[{pe['ddpg']['iqm_boot_lo']:.2f},{pe['ddpg']['iqm_boot_hi']:.2f}] "
        f"Wilcoxon p={pe['wilcoxon_signed_rank']['pvalue']:.3f}"
    )


if __name__ == "__main__":
    main()
