"""Phase 0 for the version-2 simulator: correctness checks and classical baselines.

Usage:
  python scripts/v2_phase0_verify_and_baselines.py --verify
  python scripts/v2_phase0_verify_and_baselines.py --baselines --days 40

Outputs: results/v2/phase0_verify.json, results/v2/phase0_baselines.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.baselines.v2_controllers import (  # noqa: E402
    NoControl, RecedingHorizonMPC, RuleBased, SelfConsumption,
)
from hybrid_dr.env.district_env_v2 import DistrictEnvV2, EnvV2Config  # noqa: E402
from hybrid_dr.optim.district_lp import lp_step_to_actions, solve_day  # noqa: E402

OUT = ROOT / "results" / "v2"
TRACKS = {
    "synthetic": ROOT / "data" / "aemo_nsw_prices.csv",
    "real_nsw1": ROOT / "data" / "aemo_nsw1_rrp_30min.csv",
}
TEST_FRACTION = 0.2  # last 20 % of days (chronological hold-out)


def load_prices(track: str) -> np.ndarray:
    return pd.read_csv(TRACKS[track])["price"].to_numpy(dtype=np.float64)


def test_days(env: DistrictEnvV2, n: int) -> list[int]:
    first = int(round(env.num_days * (1 - TEST_FRACTION)))
    return [int(d) for d in np.linspace(first, env.num_days - 1, n).round()]


def rollout(env: DistrictEnvV2, controller, seed: int, day: int) -> dict[str, float]:
    env.reset(seed=seed, day=day)
    controller.reset(env)
    done = False
    while not done:
        _, _, done, _ = env.step(controller.act(env))
    return env.episode_summary()


def iqm(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def verify() -> dict:
    report: dict = {}
    for track in TRACKS:
        env = DistrictEnvV2(load_prices(track), EnvV2Config(noise_off=True), seed=1)
        days = test_days(env, 15)
        rng = np.random.default_rng(0)
        replay_err, min_margin, cons_err, n_random = [], np.inf, [], 0
        worst = None
        for day in days:
            env.reset(seed=1, day=day)
            sol = solve_day(env)
            assert sol["ok"], sol
            lp = sol["system_cost"]
            # T1: replaying the LP solution in the env reproduces the LP cost.
            done, k = False, 0
            while not done:
                _, _, done, _ = env.step(lp_step_to_actions(env, sol, k))
                k += 1
            s = env.episode_summary()
            replay_err.append(abs(s["system_cost"] - lp) / max(abs(lp), 1e-9))
            cons_err.append(abs(s["served_kwh"] - s["load_kwh"]) + s["queue_end_kwh"])
            # T2: random and structured policies never beat the LP on the same day.
            for trial in range(12):
                env.reset(seed=1, day=day)
                mode = trial % 4
                done = False
                while not done:
                    if mode == 0:
                        acts = [rng.uniform(-1, 1, 2)] + [rng.uniform(-1, 1, 3) for _ in range(env.N)]
                    elif mode == 1:  # persistent random bias
                        acts = [np.zeros(2)] + [np.clip(rng.normal(0.3, 0.6, 3), -1, 1) for _ in range(env.N)]
                    elif mode == 2:  # always discharge, always defer
                        acts = [np.zeros(2)] + [np.array([-1.0, 1.0, -1.0]) for _ in range(env.N)]
                    else:  # bang-bang
                        acts = [np.zeros(2)] + [rng.choice([-1.0, 1.0], 3) for _ in range(env.N)]
                    _, _, done, _ = env.step(acts)
                s2 = env.episode_summary()
                margin = s2["system_cost"] - lp
                n_random += 1
                cons_err.append(abs(s2["served_kwh"] - s2["load_kwh"]) + s2["queue_end_kwh"])
                if margin < min_margin:
                    min_margin, worst = margin, {"day": day, "mode": mode, "cost": s2["system_cost"], "lp": lp}
        report[track] = {
            "days": len(days),
            "T1_max_replay_rel_error": float(np.max(replay_err)),
            "T2_rollouts": n_random,
            "T2_min_margin_over_lp_aud": float(min_margin),
            "T2_tightest_case": worst,
            "T3_max_energy_conservation_error_kwh": float(np.max(cons_err)),
            "pass": bool(np.max(replay_err) < 1e-4 and min_margin > -1e-6 and np.max(cons_err) < 1e-6),
        }
        print(track, json.dumps(report[track], indent=1))
    return report


def baselines(n_days: int, seed: int) -> dict:
    out: dict = {"seed": seed, "test_fraction": TEST_FRACTION, "tracks": {}}
    for track in TRACKS:
        prices = load_prices(track)
        env = DistrictEnvV2(prices, EnvV2Config(), seed=seed)
        days = test_days(env, n_days)
        ctrls = [NoControl(), SelfConsumption(), RuleBased(), RecedingHorizonMPC(6),
                 RecedingHorizonMPC(12), RecedingHorizonMPC(24), RecedingHorizonMPC(48)]
        lp_cost, rows = [], {c.name: [] for c in ctrls}
        secs = {c.name: 0.0 for c in ctrls}
        for j, day in enumerate(days):
            env.reset(seed=seed, day=day)
            sol = solve_day(env)
            lp_cost.append(sol["system_cost"])
            for c in ctrls:
                t0 = time.time()
                rows[c.name].append(rollout(env, c, seed, day))
                secs[c.name] += time.time() - t0
            print(f"[{track}] day {j + 1}/{len(days)} done", flush=True)
        lp = np.array(lp_cost)
        nc = np.array([r["system_cost"] for r in rows["no_control"]])
        res = {"days": days, "lp_cost_mean": float(lp.mean()), "lp_cost_iqm": iqm(lp), "controllers": {}}
        for name, rs in rows.items():
            cost = np.array([r["system_cost"] for r in rs])
            capture = (nc - cost) / np.maximum(nc - lp, 1e-9)
            res["controllers"][name] = {
                "cost_mean": float(cost.mean()),
                "cost_iqm": iqm(cost),
                "rho_iqm": iqm(cost / lp),
                "rho_of_sums": float(cost.sum() / lp.sum()),
                "savings_capture_iqm": iqm(capture),
                "savings_capture_of_sums": float((nc.sum() - cost.sum()) / (nc.sum() - lp.sum())),
                "peak_kw_mean": float(np.mean([r["peak_kw"] for r in rs])),
                "energy_cost_mean": float(np.mean([r["energy_cost"] for r in rs])),
                "peak_cost_mean": float(np.mean([r["peak_cost"] for r in rs])),
                "seconds_per_day": secs[name] / len(days),
                "min_margin_over_lp": float((cost - lp).min()),
            }
        res["context"] = {
            "load_kwh_per_household_day": float(np.mean([r["load_kwh"] for r in rows["no_control"]]) / env.N),
            "pv_kwh_per_household_day": float(np.mean([r["pv_kwh"] for r in rows["no_control"]]) / env.N),
            "price_mean_test_days": float(np.mean([prices[d * 48:(d + 1) * 48].mean() for d in days])),
        }
        out["tracks"][track] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--days", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.verify:
        rep = verify()
        (OUT / "phase0_verify.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if a.baselines:
        res = baselines(a.days, a.seed)
        (OUT / "phase0_baselines.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        for track, r in res["tracks"].items():
            print(f"\n== {track}  (LP mean {r['lp_cost_mean']:.2f} AUD/day) ==")
            for name, m in r["controllers"].items():
                print(f"{name:18s} cost {m['cost_mean']:8.2f}  rho {m['rho_of_sums']:.3f}  "
                      f"capture {m['savings_capture_of_sums']:+.3f}  peak {m['peak_kw_mean']:.1f} kW  "
                      f"{m['seconds_per_day']:.1f}s/day")


if __name__ == "__main__":
    main()
