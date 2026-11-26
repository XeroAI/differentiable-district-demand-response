#!/usr/bin/env python
"""Path-2 2A: CityLearn accounting / LP-abstraction admissibility probe.

Applies wholesale vs retail separation and a district flex/ESS LP abstraction
(same solve_lp used on the custom simulator) to CityLearn v2 local-evaluation
(N=3, 24-step). Primary controller is RBC — not a CityLearn MARL SOTA ranking.

Tariff-basis mix-up is applied as a reporting defect on the same episode:
score Cr_report = 0.70 * Cw against the wholesale LP while native CityLearn
KPIs remain finite.

Writes results/path2/c1/citylearn_admissibility_probe.json
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from path2_common import PATH2_DIR, ensure_dirs, rho, write_json  # noqa: E402
from run_phase5_perfect_foresight import solve_lp  # noqa: E402
from hybrid_dr.baselines.rbc import RuleBasedController  # noqa: E402
from hybrid_dr.training.trainer import build_env, load_config  # noqa: E402


def _finite_kpis(kpis: dict[str, float]) -> bool:
    if not kpis:
        return False
    return all(
        isinstance(v, (int, float)) and math.isfinite(float(v))
        for k, v in kpis.items()
        if not str(k).startswith("_")
    )


def _rollout(env, policy_fn, seed: int) -> tuple[dict[str, float], dict[str, Any], dict[str, float]]:
    obs = env.reset(seed=seed)
    done = False
    while not done:
        actions = policy_fn(obs)
        obs, _, done, _ = env.step(actions)
    summary = env.episode_summary()
    trace = env.capture_lp_trace()
    try:
        kpis = env.native_kpis()
    except Exception as exc:  # noqa: BLE001
        kpis = {"_error": str(exc)}
    return summary, trace, kpis


def _rbc_policy(n_buildings: int):
    ctrl = RuleBasedController()

    def policy(obs):
        return ctrl.select_actions(obs, n_buildings)

    return policy


def _row(
    *,
    controller: str,
    seed: int,
    summary: dict[str, float],
    trace: dict[str, Any],
    kpis: dict[str, float],
    defect: str,
    alpha_report: float | None = None,
) -> dict[str, Any]:
    lp = solve_lp(trace, served_frac=0.90)
    lp_cost = float(lp.get("cost", lp.get("lp_cost", np.nan)))
    cw = float(summary.get("wholesale_cost", np.nan))
    cr_env = float(summary.get("total_cost", summary.get("gross_cost", np.nan)))
    alpha_env = float(summary.get("alpha_mean", 1.0))
    if defect == "tariff_basis_mixup":
        a_rep = 0.70 if alpha_report is None else float(alpha_report)
        cr = a_rep * cw
        scored_rho = rho(cr, lp_cost)
        detected = bool(scored_rho is not None and scored_rho < 1.0)
    else:
        a_rep = alpha_env
        cr = cr_env
        scored_rho = rho(cw, lp_cost)
        detected = bool(scored_rho is not None and scored_rho < 1.0)

    rho_w = rho(cw, lp_cost)
    rho_arch = rho(cr, lp_cost)
    kpis_ok = _finite_kpis(kpis)

    return {
        "controller": controller,
        "defect": defect,
        "seed": seed,
        "Cw": cw,
        "Cr": cr,
        "Cr_env": cr_env,
        "alpha_mean": alpha_env,
        "alpha_report": a_rep,
        "beta_mean": float(summary.get("beta_mean", 0.0)),
        "lp_phi_0.90": lp_cost,
        "rho_w": rho_w,
        "rho_arch_style": rho_arch,
        "scored_rho": scored_rho,
        "detected_by_protocol": detected,
        "conventional_kpis_finite": kpis_ok,
        "native_kpi_keys": sorted(k for k in kpis.keys() if not str(k).startswith("_")),
        "peak_demand_kw": float(summary.get("peak_demand_kw", np.nan)),
        "lp_status": lp.get("status", lp.get("success")),
        "trace_note": trace.get("note"),
        "flex_frac_heuristic": trace.get("flex_frac_heuristic"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/citylearn.yaml")
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--phi", type=float, default=0.90)
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config(ROOT / args.config)
    cfg.setdefault("experiment", {})["backend"] = "citylearn"
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        env = build_env(cfg, seed=seed, dr_mode="hybrid", backend="citylearn")
        n = env.num_buildings
        summary, trace, kpis = _rollout(env, _rbc_policy(n), seed)
        rows.append(
            _row(
                controller="rbc",
                seed=seed,
                summary=summary,
                trace=trace,
                kpis=kpis,
                defect="clean",
            )
        )
        rows.append(
            _row(
                controller="rbc",
                seed=seed,
                summary=summary,
                trace=trace,
                kpis=kpis,
                defect="tariff_basis_mixup",
                alpha_report=0.70,
            )
        )

    clean = [r for r in rows if r["defect"] == "clean"]
    mix = [r for r in rows if r["defect"] == "tariff_basis_mixup"]
    out = {
        "study": "path2_citylearn_admissibility_probe",
        "schema": "citylearn_challenge_2023_phase_2_local_evaluation",
        "simulation_end_time_step": 24,
        "phi": args.phi,
        "lp_abstraction": (
            "District flex/ESS LP via solve_lp on CityLearn traces; "
            "flex_frac=0.50 of non-storage demand; prices scaled kWh->MWh."
        ),
        "not_a_claim": (
            "Not a CityLearn MARL SOTA ranking; not a full building-physics MILP."
        ),
        "seeds": seeds,
        "rows": rows,
        "summary": {
            "n_clean": len(clean),
            "n_mixup": len(mix),
            "clean_rho_w_ge_1_rate": float(
                np.mean([1.0 if (r["rho_w"] or 0) >= 1.0 else 0.0 for r in clean])
            ),
            "clean_rho_w_ge_0.95_rate": float(
                np.mean([1.0 if (r["rho_w"] or 0) >= 0.95 else 0.0 for r in clean])
            ),
            "mixup_detected_rate": float(
                np.mean([1.0 if r["detected_by_protocol"] else 0.0 for r in mix])
            ),
            "mixup_kpis_finite_rate": float(
                np.mean([1.0 if r["conventional_kpis_finite"] else 0.0 for r in mix])
            ),
            "mean_rho_w_clean": float(
                np.mean([r["rho_w"] for r in clean if r["rho_w"] is not None])
            ),
            "mean_rho_arch_mixup": float(
                np.mean(
                    [r["rho_arch_style"] for r in mix if r["rho_arch_style"] is not None]
                )
            ),
        },
    }
    path = PATH2_DIR / "c1" / "citylearn_admissibility_probe.json"
    write_json(path, out)
    print("Wrote", path)
    print("summary:", out["summary"])


if __name__ == "__main__":
    main()
