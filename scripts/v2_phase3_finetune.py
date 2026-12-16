"""Phase 3: fine-tune the distilled policy on the daily system cost.

The policy is rolled through a differentiable replica of the environment
(hybrid_dr.learn.diff_sim) on training days and updated with the gradient of
the cost.  Model selection uses validation days; the final number is on the
same held-out test days as the classical baselines, all evaluated in the
NumPy environment.

Usage:
  python scripts/v2_phase3_finetune.py --check
  python scripts/v2_phase3_finetune.py --track synthetic --variant e2e --init results/v2/models/distill_synthetic_e2e_s0.pt
  python scripts/v2_phase3_finetune.py --track synthetic --variant e2e            # no teacher (ablation)
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.baselines.v2_controllers import RecedingHorizonMPC, SelfConsumption  # noqa: E402
from hybrid_dr.env.district_env_v2 import DistrictEnvV2, EnvV2Config  # noqa: E402
from hybrid_dr.learn.bound_guided import VARIANTS, DistrictPolicy, rollout_cost  # noqa: E402
from hybrid_dr.learn.diff_sim import make_batch, simulate  # noqa: E402
from hybrid_dr.optim.district_lp import solve_day  # noqa: E402

OUT = ROOT / "results" / "v2"
TRACKS = {
    "synthetic": ROOT / "data" / "aemo_nsw_prices.csv",
    "real_nsw1": ROOT / "data" / "aemo_nsw1_rrp_30min.csv",
}
TEST_SEED = 42


def make_env(track: str, **kw) -> DistrictEnvV2:
    prices = pd.read_csv(TRACKS[track])["price"].to_numpy(dtype=np.float64)
    return DistrictEnvV2(prices, EnvV2Config(**kw), seed=0)


def reference(env: DistrictEnvV2, days: list[int], seed: int) -> tuple[np.ndarray, np.ndarray]:
    lp, nc = [], []
    idle = [np.zeros(2)] + [np.array([0.0, -1.0, -1.0]) for _ in range(env.N)]
    for d in days:
        env.reset(seed=seed, day=d)
        lp.append(solve_day(env)["system_cost"])
        done = False
        while not done:
            _, _, done, _ = env.step(idle)
        nc.append(env.episode_summary()["system_cost"])
    return np.array(lp), np.array(nc)


def evaluate(env, policy, days, seed, lp, nc) -> dict[str, float]:
    rows = [rollout_cost(env, policy, d, seed) for d in days]
    cost = np.array([r["system_cost"] for r in rows])
    return {
        "cost_mean": float(cost.mean()),
        "rho_of_sums": float(cost.sum() / lp.sum()),
        "savings_capture_of_sums": float((nc.sum() - cost.sum()) / (nc.sum() - lp.sum())),
        "min_margin_over_lp": float((cost - lp).min()),
        "energy_cost_mean": float(np.mean([r["energy_cost"] for r in rows])),
        "peak_cost_mean": float(np.mean([r["peak_cost"] for r in rows])),
        "peak_kw_mean": float(np.mean([r["peak_kw"] for r in rows])),
        "export_kwh_mean": float(np.mean([r["export_kwh"] for r in rows])),
    }


def check() -> None:
    """The differentiable replica must return the NumPy environment's cost."""
    for track in TRACKS:
        env = make_env(track, noise_off=True)
        worst = 0.0
        for variant in ("e2e", "none"):
            torch.manual_seed(1)
            pol = DistrictPolicy(env.agg_obs_dim, 64, variant).eval()
            pairs = [(int(d), 7) for d in np.linspace(0, env.num_days - 1, 12).round()]
            with torch.no_grad():
                sim = simulate(pol, env, make_batch(env, pairs), fc_noise=False)["cost"].numpy()
            ref = np.array([rollout_cost(env, pol, d, s)["system_cost"] for d, s in pairs])
            worst = max(worst, float(np.max(np.abs(sim - ref) / np.maximum(np.abs(ref), 1e-6))))
        print(f"{track}: max relative cost difference replica vs environment = {worst:.2e}")
        assert worst < 1e-3, "differentiable replica does not match the environment"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--track", choices=list(TRACKS), default="synthetic")
    ap.add_argument("--variant", choices=VARIANTS, default="e2e")
    ap.add_argument("--init", type=str, default="", help="distilled model to start from (empty: random init)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--batch-days", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-days", type=int, default=30)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--households", type=int, default=5)
    ap.add_argument("--demand-charge", type=float, default=0.30)
    ap.add_argument("--with-classical", action="store_true",
                    help="also evaluate self-consumption and MPC on the test days (non-default settings)")
    ap.add_argument("--train-days", type=int, default=0,
                    help="use only the last this-many days of the training period (0: all)")
    ap.add_argument("--randomise", type=int, default=0,
                    help="train on this many districts with randomised parameters (0: the nominal district only)")
    ap.add_argument("--sig-dropout", type=float, default=0.0,
                    help="share of training days with withheld broadcasts: half of them without any signal, "
                         "half with a per-step loss probability drawn uniformly from [0, 1]")
    a = ap.parse_args()
    if a.check:
        check()
        return

    env = make_env(a.track, num_households=a.households, demand_charge_aud_per_kw_day=a.demand_charge)
    default_cfg = a.households == 5 and abs(a.demand_charge - 0.30) < 1e-12
    nd = env.num_days
    n_train, n_val = int(round(0.7 * nd)), int(round(0.8 * nd))
    val_days = [int(d) for d in np.linspace(n_train, n_val - 1, a.eval_days).round()]
    test_days = [int(d) for d in np.linspace(n_val, nd - 1, a.eval_days).round()]
    lp_val, nc_val = reference(env, val_days, TEST_SEED + 1)
    lp_test, nc_test = reference(env, test_days, TEST_SEED)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng([a.seed, 23])
    if a.init:
        policy = DistrictPolicy.from_blob(torch.load(a.init))
        assert policy.variant == a.variant, "variant of --init does not match --variant"
    else:
        policy = DistrictPolicy(env.agg_obs_dim, a.hidden, a.variant)
    start = "distilled" if a.init else "scratch"
    tag = a.tag or f"{a.track}_{a.variant}_{start}_s{a.seed}"
    if not default_cfg and not a.tag:
        tag += f"_N{a.households}_dc{a.demand_charge:g}"

    pool = [env]
    if a.randomise:
        D, prng = EnvV2Config(), np.random.default_rng([a.seed, 61])
        for k in range(a.randomise):
            ls, ps = prng.uniform(0.8, 1.3), prng.uniform(0.6, 1.1)
            eta = float(prng.uniform(0.88, 0.97))
            pool.append(make_env(
                a.track, num_households=a.households, demand_charge_aud_per_kw_day=a.demand_charge,
                household_seed=1000 + k, ess_eta_c=eta, ess_eta_d=eta,
                ess_capacity_kwh=float(D.ess_capacity_kwh * prng.uniform(0.7, 1.1)),
                ess_max_power_kw=float(D.ess_max_power_kw * prng.uniform(0.5, 1.1)),
                daily_energy_kwh_lo=float(ls * D.daily_energy_kwh_lo), daily_energy_kwh_hi=float(ls * D.daily_energy_kwh_hi),
                pv_kw_lo=float(ps * D.pv_kw_lo), pv_kw_hi=float(ps * D.pv_kw_hi),
                max_defer_steps=int(prng.choice([4, 6, 8]))))
        tag += "_dr"
    opt = torch.optim.Adam(policy.parameters(), lr=a.lr)
    val0 = evaluate(env, policy, val_days, TEST_SEED + 1, lp_val, nc_val)
    print(f"start ({start}): val capture {val0['savings_capture_of_sums']:.3f}", flush=True)
    best = (val0["savings_capture_of_sums"], 0, copy.deepcopy(policy.blob()))
    history = [{"update": 0, "val": val0}]
    t0 = time.time()
    run = 0.0
    for u in range(1, a.updates + 1):
        pairs = [(int(rng.integers(n_train - a.train_days if a.train_days else 0, n_train)), int(rng.integers(1000, 10**6))) for _ in range(a.batch_days)]
        tr_env = pool[int(rng.integers(0, len(pool)))]
        batch = make_batch(tr_env, pairs)
        policy.train()
        drop = None
        if a.sig_dropout > 0:
            g = torch.rand(a.batch_days, 3)
            drop = torch.where(g[:, 0] < a.sig_dropout, torch.where(g[:, 1] < 0.5, torch.ones(a.batch_days), g[:, 2]),
                               torch.zeros(a.batch_days))
        out = simulate(policy, tr_env, batch, drop_p=drop)
        loss = out["cost"].mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        run = 0.98 * run + 0.02 * float(loss) if u > 1 else float(loss)
        if u % a.eval_every == 0:
            policy.eval()
            val = evaluate(env, policy, val_days, TEST_SEED + 1, lp_val, nc_val)
            history.append({"update": u, "train_cost_ema": run, "val": val})
            print(f"update {u}: train cost {run:.2f}  val capture {val['savings_capture_of_sums']:.3f}  "
                  f"rho {val['rho_of_sums']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
            if val["savings_capture_of_sums"] > best[0]:
                best = (val["savings_capture_of_sums"], u, copy.deepcopy(policy.blob()))

    final = DistrictPolicy.from_blob(best[2])
    test = evaluate(env, final, test_days, TEST_SEED, lp_test, nc_test)
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    torch.save(best[2], OUT / "models" / f"finetune_{tag}.pt")
    if default_cfg:
        base = json.loads((OUT / "phase0_baselines.json").read_text(encoding="utf-8"))["tracks"][a.track]
        ref = {k: v["savings_capture_of_sums"] for k, v in base["controllers"].items()}
        days_match = base["days"] == test_days
    else:
        ref, days_match = {}, True
        if a.with_classical:
            for ctrl in (SelfConsumption(), RecedingHorizonMPC(6), RecedingHorizonMPC(12), RecedingHorizonMPC(24)):
                cost = []
                for d in test_days:
                    env.reset(seed=TEST_SEED, day=d)
                    ctrl.reset(env)
                    done = False
                    while not done:
                        _, _, done, _ = env.step(ctrl.act(env))
                    cost.append(env.episode_summary()["system_cost"])
                ref[ctrl.name] = float((nc_test.sum() - np.sum(cost)) / (nc_test.sum() - lp_test.sum()))
    res = {"args": vars(a), "best_update": best[1], "history": history, "test": test, "test_days": test_days,
           "baseline_days_match": days_match, "lp_cost_mean_test": float(lp_test.mean()),
           "no_control_cost_mean_test": float(nc_test.mean()), "baseline_savings_capture": ref}
    (OUT / f"phase3_{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n== {tag}: TEST (best update {best[1]}) capture {test['savings_capture_of_sums']:.3f}  "
          f"rho {test['rho_of_sums']:.3f}  cost {test['cost_mean']:.2f}  energy {test['energy_cost_mean']:.2f}  "
          f"peak {test['peak_cost_mean']:.2f}  min margin {test['min_margin_over_lp']:.4f}")
    print("baselines: " + "  ".join(f"{k} {v:.3f}" for k, v in ref.items()))


if __name__ == "__main__":
    main()
