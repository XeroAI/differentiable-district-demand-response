#!/usr/bin/env python
"""Phase 10: strengthened short-horizon MPC ablation under Phase 6 physics.

Writes results/phase10_mpc_ablation.json. Does not overwrite Phase 9 or Suite E.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.training.trainer import evaluate_baseline, load_config  # noqa: E402
from hybrid_dr.utils.device import print_device_info  # noqa: E402


def main() -> None:
    print_device_info()
    base = load_config(ROOT / "configs/phase6.yaml")
    seed = 42
    horizons = [6, 12, 24]
    out = {
        "phase": 10,
        "item": "mpc_ablation",
        "config": "configs/phase6.yaml",
        "seed": seed,
        "physics_version": base.get("environment", {}).get("physics_version"),
        "methods": {},
        "note": (
            "Strengthened ShortHorizonMPC: obs-derived forecasts, soft peak vs "
            "0.85*max_grid, Phase-6 defer mapping, AdaptiveMPC-compatible aggregator. "
            "Phase 9 JSON retained as historical weak-foil reference."
        ),
    }

    for name in ["rbc", "adaptive_mpc", "forecast_only"]:
        print(f"\n=== {name} ===")
        metrics = evaluate_baseline(name, base, seed=seed)
        out["methods"][name] = _slim(metrics)
        _print(name, out["methods"][name])

    for h in horizons:
        key = f"short_horizon_mpc_h{h}"
        print(f"\n=== {key} ===")
        cfg = copy.deepcopy(base)
        cfg.setdefault("environment", {})["mpc_horizon"] = h
        cfg["environment"]["mpc_peak_weight"] = 5.0
        metrics = evaluate_baseline("short_horizon_mpc", cfg, seed=seed)
        out["methods"][key] = _slim(metrics)
        out["methods"][key]["mpc_horizon"] = h
        _print(key, out["methods"][key])

    suite_e = {}
    se_path = ROOT / "results" / "phase6_suite_e.json"
    if se_path.exists():
        suite_e = json.loads(se_path.read_text(encoding="utf-8")).get("main", {})
    out["suite_e_reference"] = {}
    for m in ["attention_maddpg", "maddpg", "ddpg"]:
        if m in suite_e:
            out["suite_e_reference"][m] = {
                "total_cost": suite_e[m].get("total_cost"),
                "cost_per_served": suite_e[m].get("cost_per_served"),
                "peak_demand_kw": suite_e[m].get("peak_demand_kw"),
                "served_frac_mean": suite_e[m].get("served_frac_mean"),
            }

    path = ROOT / "results" / "phase10_mpc_ablation.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", path)


def _slim(metrics: dict) -> dict:
    keys = [
        "total_cost",
        "cost_per_served",
        "peak_demand_kw",
        "energy_grid_import",
        "served_frac_mean",
        "incentive_paid",
        "par",
        "self_sufficiency_mean",
    ]
    return {k: metrics[k] for k in keys if k in metrics}


def _print(name: str, m: dict) -> None:
    print(
        f"{name}: cost={m['total_cost']:.2f} "
        f"cps={m.get('cost_per_served', float('nan')):.4f} "
        f"peak={m.get('peak_demand_kw', float('nan')):.2f} "
        f"served={m.get('served_frac_mean', float('nan')):.3f}"
    )


if __name__ == "__main__":
    main()
