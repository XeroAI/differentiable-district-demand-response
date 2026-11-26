#!/usr/bin/env python
"""Phase A verification: fixed wrapper metrics + native CityLearn KPIs.

Run in .venv-citylearn (PyCharm):
  python scripts/verify_citylearn_metrics.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.env.citylearn_env import CITYLEARN_AVAILABLE, HybridDRCityLearnEnv
from hybrid_dr.env.district_env import EnvConfig


def main() -> None:
    if not CITYLEARN_AVAILABLE:
        print("ERROR: citylearn not available in this environment.")
        print("Activate .venv-citylearn first.")
        sys.exit(1)

    env = HybridDRCityLearnEnv(
        EnvConfig(dr_mode="hybrid"),
        seed=42,
        simulation_end_time_step=24,
    )
    obs = env.reset()
    print(f"CITYLEARN_AVAILABLE: {CITYLEARN_AVAILABLE}")
    print(f"buildings: {env.num_buildings} | agents: {env.num_agents} | obs0: {obs[0].shape}")

    done = False
    steps = 0
    while not done and steps < 48:
        acts = [np.zeros(2, dtype=np.float32) for _ in range(env.num_agents)]
        obs, rewards, done, info = env.step(acts)
        steps += 1

    summary = env.episode_summary()
    print("\n=== Wrapper episode_summary (after zero-action episode) ===")
    for k, v in summary.items():
        print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\n=== Native CityLearn evaluate() district KPIs ===")
    try:
        kpis = env.native_kpis()
        if not kpis:
            print("  (empty KPI dict)")
        for k in sorted(kpis.keys()):
            print(f"  {k}: {kpis[k]:.6f}")
    except Exception as e:
        print(f"  ERROR calling native_kpis(): {type(e).__name__}: {e}")
        sys.exit(1)

    # Sanity checks for Phase A
    ok = True
    if summary.get("self_sufficiency_mean", 0.0) <= 0.0 and summary.get("pv_generation_total", 0.0) <= 0.0:
        print("\nWARN: PV/self-sufficiency still zero — check solar_generation extraction.")
        ok = False
    else:
        print("\nOK: PV / self-sufficiency are non-zero (or PV present).")

    if abs(summary.get("comfort_violation_total", 0.0) - 254.37) < 0.1:
        print("WARN: comfort still looks like the old constant (~254).")
        ok = False
    else:
        print("OK: comfort is no longer the old constant 254.37.")

    if "cost_total" in kpis or "electricity_consumption_total" in kpis:
        print("OK: native CityLearn KPIs available.")
    else:
        print("WARN: expected native KPI keys missing:", list(kpis.keys())[:10])
        ok = False

    print("\nPhase A verify:", "PASS" if ok else "CHECK WARNINGS")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
