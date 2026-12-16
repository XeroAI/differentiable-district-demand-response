"""Phases 1-2: teacher dataset, distillation with DAgger, and the go/no-go test.

Day split (chronological): first 70 % train, next 10 % validation, last 20 % test.
The test days and seed match scripts/v2_phase0_verify_and_baselines.py, so the
numbers are directly comparable with results/v2/phase0_baselines.json.

Usage:
  python scripts/v2_phase2_distill.py --track synthetic --variant lp
  python scripts/v2_phase2_distill.py --track real_nsw1 --variant e2e --iters 6

Outputs: results/v2/phase2_<track>_<variant>_s<seed>.json and a model file in results/v2/models/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.env.district_env_v2 import DistrictEnvV2, EnvV2Config  # noqa: E402
from hybrid_dr.learn.bound_guided import (  # noqa: E402
    VARIANTS, DistrictPolicy, collect_day, concat, rollout_cost, train,
)
from hybrid_dr.optim.district_lp import solve_day  # noqa: E402

OUT = ROOT / "results" / "v2"
TRACKS = {
    "synthetic": ROOT / "data" / "aemo_nsw_prices.csv",
    "real_nsw1": ROOT / "data" / "aemo_nsw1_rrp_30min.csv",
}
TEST_SEED = 42
_ENV: DistrictEnvV2 | None = None


def make_env(track: str) -> DistrictEnvV2:
    prices = pd.read_csv(TRACKS[track])["price"].to_numpy(dtype=np.float64)
    return DistrictEnvV2(prices, EnvV2Config(), seed=0)


def _init(track: str) -> None:
    global _ENV
    torch.set_num_threads(1)
    _ENV = make_env(track)


def _collect(job):
    day, seed, blob = job
    policy = DistrictPolicy.from_blob(blob) if blob is not None else None
    return collect_day(_ENV, day, seed, policy)


def _reference(job):
    day, seed = job
    _ENV.reset(seed=seed, day=day)
    lp = solve_day(_ENV)["system_cost"]
    _ENV.reset(seed=seed, day=day)
    done = False
    idle = [np.zeros(2)] + [np.array([0.0, -1.0, -1.0]) for _ in range(_ENV.N)]
    while not done:
        _, _, done, _ = _ENV.step(idle)
    return lp, _ENV.episode_summary()["system_cost"]


def _evaluate(job):
    day, seed, blob = job
    s = rollout_cost(_ENV, DistrictPolicy.from_blob(blob), day, seed)
    return s["system_cost"], s["peak_kw"]


def score(cost, lp, nc) -> dict[str, float]:
    cost, lp, nc = map(np.asarray, (cost, lp, nc))
    return {
        "cost_mean": float(cost.mean()),
        "rho_of_sums": float(cost.sum() / lp.sum()),
        "savings_capture_of_sums": float((nc.sum() - cost.sum()) / (nc.sum() - lp.sum())),
        "min_margin_over_lp": float((cost - lp).min()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=list(TRACKS), default="synthetic")
    ap.add_argument("--variant", choices=VARIANTS, default="lp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=6, help="DAgger iterations after the teacher round")
    ap.add_argument("--days0", type=int, default=300, help="teacher-driven days")
    ap.add_argument("--days-iter", type=int, default=150, help="learner-driven days per DAgger iteration")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--eval-days", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()

    env = make_env(a.track)
    nd = env.num_days
    n_train, n_val = int(round(0.7 * nd)), int(round(0.8 * nd))
    val_days = [int(d) for d in np.linspace(n_train, n_val - 1, a.eval_days).round()]
    test_days = [int(d) for d in np.linspace(n_val, nd - 1, a.eval_days).round()]
    rng = np.random.default_rng([a.seed, 11])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = f"{a.track}_{a.variant}_s{a.seed}"
    (OUT / "models").mkdir(parents=True, exist_ok=True)

    def draw(n):  # (day, household-randomness seed) pairs from the training range
        return [(int(rng.integers(0, n_train)), int(rng.integers(1000, 10**6))) for _ in range(n)]

    with Pool(a.workers, initializer=_init, initargs=(a.track,)) as pool:
        ref_val = pool.map(_reference, [(d, TEST_SEED + 1) for d in val_days])
        ref_test = pool.map(_reference, [(d, TEST_SEED) for d in test_days])
        lp_val, nc_val = map(np.array, zip(*ref_val))
        lp_test, nc_test = map(np.array, zip(*ref_test))

        t0 = time.time()
        parts = pool.map(_collect, [(d, s, None) for d, s in draw(a.days0)], chunksize=4)
        print(f"teacher round: {a.days0} days in {time.time() - t0:.0f}s", flush=True)
        policy = DistrictPolicy(env.agg_obs_dim, a.hidden, a.variant)
        history, best = [], None
        for it in range(a.iters + 1):
            data = concat(parts)
            t0 = time.time()
            losses = train(policy, data, epochs=a.epochs, device=device, seed=a.seed * 100 + it)
            blob = policy.blob()
            ev = pool.map(_evaluate, [(d, TEST_SEED + 1, blob) for d in val_days])
            val = score([e[0] for e in ev], lp_val, nc_val)
            row = {"iter": it, "samples": int(data["agg"].shape[0]), **losses, "val": val,
                   "train_seconds": time.time() - t0}
            history.append(row)
            print(f"iter {it}: steps {row['samples']}  loss_hh {losses['loss_household']:.4f}  "
                  f"loss_sig {losses['loss_signal']:.4f}  val capture {val['savings_capture_of_sums']:.3f}  "
                  f"rho {val['rho_of_sums']:.3f}", flush=True)
            if best is None or val["savings_capture_of_sums"] > best[0]:
                best = (val["savings_capture_of_sums"], it, blob)
            if it < a.iters:
                parts += pool.map(_collect, [(d, s, blob) for d, s in draw(a.days_iter)], chunksize=4)

        ev = pool.map(_evaluate, [(d, TEST_SEED, best[2]) for d in test_days])
    test = score([e[0] for e in ev], lp_test, nc_test)
    test["peak_kw_mean"] = float(np.mean([e[1] for e in ev]))
    torch.save(best[2], OUT / "models" / f"distill_{tag}.pt")

    base = json.loads((OUT / "phase0_baselines.json").read_text(encoding="utf-8"))["tracks"][a.track]
    same_days = base["days"] == test_days
    ref = {k: v["savings_capture_of_sums"] for k, v in base["controllers"].items()}
    res = {"args": vars(a), "best_iter": best[1], "history": history, "test": test,
           "test_days": test_days, "lp_cost_mean_test": float(lp_test.mean()),
           "baseline_days_match": same_days, "baseline_savings_capture": ref}
    (OUT / f"phase2_{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n== {tag}: TEST (best iter {best[1]}) capture {test['savings_capture_of_sums']:.3f}  "
          f"rho {test['rho_of_sums']:.3f}  cost {test['cost_mean']:.2f}  min margin {test['min_margin_over_lp']:.4f}")
    print("baselines (same days: %s): " % same_days + "  ".join(f"{k} {v:.3f}" for k, v in ref.items()))


if __name__ == "__main__":
    main()
