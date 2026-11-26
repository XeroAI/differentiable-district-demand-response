#!/usr/bin/env python
"""Merge CityLearn week per-seed JSONs into multiseed + attention ablation summary."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _mean_std(rows: list[dict], key: str) -> tuple[float | None, float | None]:
    vals = []
    for r in rows:
        if key in r:
            vals.append(float(r[key]))
        elif "native_citylearn_kpis" in r and key in r["native_citylearn_kpis"]:
            vals.append(float(r["native_citylearn_kpis"][key]))
    if not vals:
        return None, None
    arr = np.asarray(vals, dtype=float)
    return float(arr.mean()), float(arr.std())


def main() -> None:
    seeds = [42, 7, 123]
    methods = ["ddpg", "maddpg", "attention_maddpg"]
    rows: dict[str, list[dict]] = {m: [] for m in methods}
    for seed in seeds:
        path = ROOT / "results" / f"citylearn_week_results_seed{seed}.json"
        if not path.exists():
            print("Missing", path)
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for m in methods:
            if m in data.get("methods", {}):
                rows[m].append(data["methods"][m])

    out = {
        "benchmark": "citylearn_week",
        "horizon_steps": 168,
        "actuate_cooling": True,
        "seeds": seeds,
        "methods": {},
        "note": "7-day CityLearn phase-2 campaign; does not overwrite 24-step citylearn_multiseed_results.json",
    }
    for m, lst in rows.items():
        if not lst:
            continue
        entry: dict = {"n": len(lst)}
        for key in [
            "total_cost",
            "peak_demand_kw",
            "par",
            "comfort_violation_total",
            "cost_total",
            "electricity_consumption_total",
            "daily_peak_average",
            "discomfort_proportion",
        ]:
            mean, std = _mean_std(lst, key)
            if mean is not None:
                entry[key] = mean
                entry[f"{key}_std"] = std
        # Prefer nested native keys if present
        native_keys = [
            "cost_total",
            "electricity_consumption_total",
            "daily_peak_average",
            "discomfort_proportion",
        ]
        for nk in native_keys:
            vals = []
            for r in lst:
                nat = r.get("native_citylearn_kpis") or {}
                if nk in nat:
                    vals.append(float(nat[nk]))
            if vals:
                arr = np.asarray(vals, dtype=float)
                entry[f"native_{nk}"] = float(arr.mean())
                entry[f"native_{nk}_std"] = float(arr.std())
        out["methods"][m] = entry

    path = ROOT / "results" / "citylearn_week_multiseed.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", path)

    # Attention ablation from seed 42 week file if both methods present
    s42 = ROOT / "results" / "citylearn_week_results_seed42.json"
    if s42.exists():
        data = json.loads(s42.read_text(encoding="utf-8"))
        abl = {
            "seed": 42,
            "horizon_steps": 168,
            "with_attention": data.get("methods", {}).get("attention_maddpg"),
            "without_attention": data.get("methods", {}).get("maddpg"),
        }
        ap = ROOT / "results" / "citylearn_week_attention_ablation.json"
        ap.write_text(json.dumps(abl, indent=2), encoding="utf-8")
        print("Wrote", ap)


if __name__ == "__main__":
    main()
