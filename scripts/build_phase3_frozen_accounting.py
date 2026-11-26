#!/usr/bin/env python
"""Build Phase-3 frozen gross/net tables from existing Suite A/B JSON (no retrain)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
T = 48  # episode steps


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def row(name, m):
    gross = float(m["total_cost"])
    inc = float(m.get("incentive_paid", 0.0))
    mean_d = float(m.get("mean_demand_kw", 0.0))
    s = float(m.get("self_sufficiency_mean", 0.0))
    g = mean_d * T
    # S = P/(G+P) => P = S*G/(1-S)
    p = (s * g / (1.0 - s)) if s < 0.999 else 0.0
    return {
        "method": name,
        "gross": gross,
        "incentive": inc,
        "net_consumer": gross - inc,
        "net_system": gross + inc,
        "peak": float(m.get("peak_demand_kw", 0.0)),
        "mean_demand": mean_d,
        "grid_import_proxy": g,
        "pv_used_proxy": p,
        "self_suff": s,
        "cost_per_grid_proxy": gross / max(g, 1e-6),
    }


def main():
    main_r = load("main_results.json")
    abl = load("ablation_results.json")
    suite_a = {k: row(k, v) for k, v in main_r["methods"].items()}
    suite_b = {
        k: row(k, abl["ablations"][k])
        for k in (
            "dr_mode_price_only",
            "dr_mode_incentive_only",
            "dr_mode_hybrid",
            "with_attention",
            "without_attention",
        )
    }
    out = {
        "notes": {
            "gross": "Frozen total_cost = procurement under effective price",
            "energy_proxy": "grid_import_proxy = mean_demand_kw * 48; pv_used from self_sufficiency identity; flex curtailment not recoverable from frozen logs",
        },
        "suite_a": suite_a,
        "suite_b": suite_b,
    }
    path = RES / "phase3_frozen_cost_accounting.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", path)
    for label, block in (("A", suite_a), ("B", suite_b)):
        print(f"\nSuite {label}")
        for k, r in block.items():
            print(
                f"  {k:28s} gross={r['gross']:8.3f} inc={r['incentive']:8.4f} "
                f"net_c={r['net_consumer']:8.3f} G≈{r['grid_import_proxy']:7.2f} "
                f"P≈{r['pv_used_proxy']:7.2f} $/G={r['cost_per_grid_proxy']:.4f}"
            )


if __name__ == "__main__":
    main()
