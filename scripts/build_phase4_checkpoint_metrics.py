#!/usr/bin/env python
"""Phase 4 M6: recompute final-k and best-checkpoint metrics from training histories.

Protocol (frozen for manuscript):
  - final_k_mean: mean of last k=3 periodic history points (episodes 160,180,200)
  - best_checkpoint: history point with minimum total_cost
  - post_train_eval: existing top-level metrics (5-episode eval after training)

Does not overwrite Suite A/B JSON; writes results/phase4_checkpoint_protocol.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
K = 3
KEYS = [
    "total_cost",
    "peak_demand_kw",
    "par",
    "comfort_violation_total",
    "self_sufficiency_mean",
    "mean_demand_kw",
    "incentive_paid",
]


def from_history(history: list[dict], k: int = K) -> dict:
    if not history:
        return {}
    last_k = history[-k:]
    best = min(history, key=lambda h: float(h.get("total_cost", 1e18)))
    out = {
        "k": k,
        "final_k_episodes": [h.get("episode") for h in last_k],
        "best_episode": best.get("episode"),
    }
    for key in KEYS:
        if key not in last_k[0]:
            continue
        vals = np.array([float(h[key]) for h in last_k], dtype=float)
        out[f"{key}_final_k_mean"] = float(vals.mean())
        out[f"{key}_final_k_std"] = float(vals.std())
        out[f"{key}_best"] = float(best[key])
        out[f"{key}_last_hist"] = float(history[-1][key])
    return out


def post_eval(block: dict) -> dict:
    return {k: block[k] for k in KEYS if k in block}


def process_block(name: str, block: dict) -> dict:
    row = {"name": name, "post_train_eval": post_eval(block)}
    th = block.get("training_history")
    if th:
        row["from_history"] = from_history(th)
    return row


def main() -> None:
    out = {
        "protocol": {
            "k": K,
            "final_k_mean": f"mean of last {K} periodic training-history checkpoints",
            "best_checkpoint": "min total_cost among periodic history points",
            "post_train_eval": "existing top-level metrics after training (5-episode eval)",
            "note": (
                "History points are in-training episode summaries at eval_interval, "
                "not a held-out validation split. They are the best available proxy "
                "for final-k / best-checkpoint without retraining."
            ),
        },
        "suite_a_main": {},
        "suite_b_ablations": {},
        "suite_c_marl_ddpg": {"seeds": [], "summary": {}},
        "citylearn_attention_ablation": {},
    }

    main_r = json.loads((RES / "main_results.json").read_text(encoding="utf-8"))
    for name, block in main_r["methods"].items():
        out["suite_a_main"][name] = process_block(name, block)

    abl = json.loads((RES / "ablation_results.json").read_text(encoding="utf-8"))
    for name, block in abl["ablations"].items():
        out["suite_b_ablations"][name] = process_block(name, block)
    for sname, block in abl.get("robustness", {}).items():
        if isinstance(block, dict) and "training_history" in block:
            out["suite_b_ablations"][f"stress_{sname}"] = process_block(sname, block)

    marl = json.loads((RES / "marl_vs_ddpg_seeds.json").read_text(encoding="utf-8"))
    seed_rows = []
    for s in marl["seeds"]:
        seed = s["seed"]
        attn = process_block(f"attn_{seed}", s["attention_maddpg"])
        ddpg = process_block(f"ddpg_{seed}", s["ddpg"])
        seed_rows.append({"seed": seed, "attention_maddpg": attn, "ddpg": ddpg})
    out["suite_c_marl_ddpg"]["seeds"] = seed_rows

    # Suite C summary under final-k
    def collect(method: str, field: str) -> list[float]:
        vals = []
        for row in seed_rows:
            fh = row[method].get("from_history", {})
            if f"{field}_final_k_mean" in fh:
                vals.append(fh[f"{field}_final_k_mean"])
        return vals

    for method in ("attention_maddpg", "ddpg"):
        costs = collect(method, "total_cost")
        peaks = collect(method, "peak_demand_kw")
        out["suite_c_marl_ddpg"]["summary"][method] = {
            "total_cost_final_k_mean": float(np.mean(costs)) if costs else None,
            "total_cost_final_k_std": float(np.std(costs)) if costs else None,
            "peak_final_k_mean": float(np.mean(peaks)) if peaks else None,
            "peak_final_k_std": float(np.std(peaks)) if peaks else None,
            "median_cost_final_k": float(np.median(costs)) if costs else None,
        }

    # winners under final-k
    wins = {"attention": 0, "ddpg": 0}
    for row in seed_rows:
        ac = row["attention_maddpg"]["from_history"]["total_cost_final_k_mean"]
        dc = row["ddpg"]["from_history"]["total_cost_final_k_mean"]
        if ac < dc:
            wins["attention"] += 1
        else:
            wins["ddpg"] += 1
    out["suite_c_marl_ddpg"]["summary"]["final_k_wins"] = wins

    cab = json.loads((RES / "citylearn_attention_ablation.json").read_text(encoding="utf-8"))
    variants = cab.get("variants") or cab.get("methods") or {}
    for name, block in variants.items():
        out["citylearn_attention_ablation"][name] = process_block(name, block)

    path = RES / "phase4_checkpoint_protocol.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", path)

    # Print key comparisons
    print("\nSuite A Attention:")
    a = out["suite_a_main"]["attention_maddpg"]
    print("  post_eval", a["post_train_eval"].get("total_cost"))
    print("  final_k ", a["from_history"].get("total_cost_final_k_mean"))
    print("  best    ", a["from_history"].get("total_cost_best"))
    print("\nSuite B with/without attention:")
    for n in ("with_attention", "without_attention"):
        b = out["suite_b_ablations"][n]
        print(
            n,
            "post",
            round(b["post_train_eval"]["total_cost"], 3),
            "final_k",
            round(b["from_history"]["total_cost_final_k_mean"], 3),
            "best",
            round(b["from_history"]["total_cost_best"], 3),
        )
    print("\nSuite C final-k wins", wins)
    print("Suite C summary", json.dumps(out["suite_c_marl_ddpg"]["summary"], indent=2))


if __name__ == "__main__":
    main()
