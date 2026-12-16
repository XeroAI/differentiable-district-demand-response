"""Phase 5: evaluation-only robustness studies for the trained controllers (no retraining).

  full      every day of the test period (last 20%), not only the 30 reported days;
            per-day costs are stored so that paired statistics can be computed
  mismatch  the district differs from the one used in training (battery, load, PV, forecast
            error, deferral deadline, number of households); the LP bound and the classical
            controllers use the true (changed) district
  transfer  controllers trained on one price track, tested on the other

Each part writes results/v2/phase5_<part>_<track>.json and is skipped when that file exists.

Usage:  python scripts/v2_phase5_robustness.py [--parts full mismatch transfer] [--tracks ...]
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "figures").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.baselines.v2_controllers import RecedingHorizonMPC, SelfConsumption  # noqa: E402
from hybrid_dr.env.district_env_v2 import DistrictEnvV2, EnvV2Config  # noqa: E402
from hybrid_dr.learn.bound_guided import DistrictPolicy, rollout_cost  # noqa: E402
from hybrid_dr.optim.district_lp import solve_day  # noqa: E402

OUT = ROOT / "results" / "v2"
TRACKS = {
    "synthetic": ROOT / "data" / "aemo_nsw_prices.csv",
    "real_nsw1": ROOT / "data" / "aemo_nsw1_rrp_30min.csv",
}
TEST_SEED = 42
D = EnvV2Config()
SCENARIOS = {  # name -> config overrides (training used the defaults)
    "nominal": {},
    "eta_0.90": {"ess_eta_c": 0.90, "ess_eta_d": 0.90},
    "capacity_0.8": {"ess_capacity_kwh": 0.8 * D.ess_capacity_kwh},
    "power_0.6": {"ess_max_power_kw": 0.6 * D.ess_max_power_kw},
    "load_1.2": {"daily_energy_kwh_lo": 1.2 * D.daily_energy_kwh_lo, "daily_energy_kwh_hi": 1.2 * D.daily_energy_kwh_hi},
    "pv_0.7": {"pv_kw_lo": 0.7 * D.pv_kw_lo, "pv_kw_hi": 0.7 * D.pv_kw_hi},
    "deadline_2h": {"max_defer_steps": 4},
    "forecast_x2": {"price_fc_sigma": 2 * D.price_fc_sigma, "pv_fc_sigma": 2 * D.pv_fc_sigma,
                    "load_fc_sigma": 2 * D.load_fc_sigma},
    "new_households": {"household_seed": 1},
    "N_10": {"num_households": 10},
    "N_20": {"num_households": 20},
}


def make_env(track: str, **kw) -> DistrictEnvV2:
    prices = pd.read_csv(TRACKS[track])["price"].to_numpy(dtype=np.float64)
    return DistrictEnvV2(prices, EnvV2Config(**kw), seed=0)


SUFFIX = ""  # "_dr": controllers trained on randomised districts


def policies(track: str) -> list[DistrictPolicy]:
    files = sorted(glob.glob(str(OUT / "models" / f"finetune_{track}_e2e_scratch_s?{SUFFIX}.pt")))
    assert files, "no trained controllers found"
    return [DistrictPolicy.from_blob(torch.load(f)).eval() for f in files]


def split(env: DistrictEnvV2, n: int = 30) -> tuple[list[int], list[int]]:
    nd = env.num_days
    n_val = int(round(0.8 * nd))
    return [int(d) for d in np.linspace(n_val, nd - 1, n).round()], list(range(n_val, nd))


def run_ctrl(env, ctrl, day: int) -> float:
    env.reset(seed=TEST_SEED, day=day)
    ctrl.reset(env)
    done = False
    while not done:
        _, _, done, _ = env.step(ctrl.act(env))
    return float(env.episode_summary()["system_cost"])


def costs(env, days, pols, classical) -> dict[str, list]:
    """Per-day costs: LP bound, no control, classical controllers, and every policy seed."""
    idle = [np.zeros(2)] + [np.array([0.0, -1.0, -1.0]) for _ in range(env.N)]
    out: dict[str, list] = {"lp": [], "no_control": [], **{c.name: [] for c in classical},
                            "proposed": [[] for _ in pols]}
    for d in days:
        env.reset(seed=TEST_SEED, day=d)
        out["lp"].append(float(solve_day(env)["system_cost"]))
        done = False
        while not done:
            _, _, done, _ = env.step(idle)
        out["no_control"].append(float(env.episode_summary()["system_cost"]))
        for c in classical:
            out[c.name].append(run_ctrl(env, c, d))
        for k, p in enumerate(pols):
            out["proposed"][k].append(float(rollout_cost(env, p, d, TEST_SEED)["system_cost"]))
    return out


def capture(c: dict, key: str) -> float | list[float]:
    lp, nc = np.sum(c["lp"]), np.sum(c["no_control"])
    if key == "proposed":
        return [float((nc - np.sum(x)) / (nc - lp)) for x in c["proposed"]]
    return float((nc - np.sum(c[key])) / (nc - lp))


def summarise(c: dict) -> dict:
    s = {k: capture(c, k) for k in c if k not in ("lp", "no_control")}
    p = np.array(s["proposed"])
    s["proposed_mean"], s["proposed_sd"] = float(p.mean()), float(p.std(ddof=1)) if p.size > 1 else 0.0
    s["proposed_min_margin_over_lp"] = float(min((np.array(x) - np.array(c["lp"])).min() for x in c["proposed"]))
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["mismatch", "transfer", "full"])
    ap.add_argument("--tracks", nargs="+", default=list(TRACKS))
    ap.add_argument("--suffix", default="", help='model suffix, e.g. "_dr"')
    a = ap.parse_args()
    global SUFFIX
    SUFFIX = a.suffix
    t0 = time.time()
    for part in a.parts:
        for track in a.tracks:
            f = OUT / f"phase5_{part}_{track}{SUFFIX}.json"
            if f.exists():
                continue
            if part == "full":
                env = make_env(track)
                _, days = split(env)
                c = costs(env, days, policies(track),
                          [SelfConsumption(), RecedingHorizonMPC(6), RecedingHorizonMPC(12), RecedingHorizonMPC(24)])
                res = {"days": days, "costs": c, "capture": summarise(c)}
                print(f"[{time.time() - t0:.0f}s] full {track} ({len(days)} days): "
                      + json.dumps({k: v for k, v in res["capture"].items() if k != "proposed"}), flush=True)
            elif part == "mismatch":
                res = {}
                for name, kw in SCENARIOS.items():
                    env = make_env(track, **kw)
                    days, _ = split(env)
                    c = costs(env, days, policies(track),
                              [SelfConsumption(), RecedingHorizonMPC(12), RecedingHorizonMPC(24)])
                    res[name] = {"overrides": kw, "capture": summarise(c), "lp_cost_mean": float(np.mean(c["lp"])),
                                 "no_control_cost_mean": float(np.mean(c["no_control"]))}
                    print(f"[{time.time() - t0:.0f}s] mismatch {track} {name}: "
                          + json.dumps({k: round(v, 4) for k, v in res[name]["capture"].items() if k != "proposed"}),
                          flush=True)
                    f.with_suffix(".partial.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            elif part == "transfer":
                other = [t for t in TRACKS if t != track][0]
                env = make_env(track)
                days, _ = split(env)
                c = costs(env, days, policies(other), [])
                res = {"trained_on": other, "tested_on": track, "capture": summarise(c)}
                print(f"[{time.time() - t0:.0f}s] transfer {other} -> {track}: {res['capture']['proposed_mean']:.4f} "
                      f"+- {res['capture']['proposed_sd']:.4f}", flush=True)
            else:
                raise SystemExit(f"unknown part {part}")
            f.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
