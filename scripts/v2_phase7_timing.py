"""Computation per control step of MPC and of the proposed controller for several district sizes.

Run on an otherwise idle machine.  The proposed controller uses the networks trained for N=5
(the household network is shared, so it serves any N).  Writes results/v2/phase7_timing.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_phase5_robustness as p5  # noqa: E402
from hybrid_dr.baselines.v2_controllers import RecedingHorizonMPC  # noqa: E402
from hybrid_dr.learn.bound_guided import household_static  # noqa: E402


def main() -> None:
    torch.set_num_threads(1)
    pol = p5.policies("real_nsw1")[0]
    out: dict = {"params": int(sum(p.numel() for p in pol.parameters())), "ms_per_step": {}}
    for n in (5, 10, 20):
        env = p5.make_env("real_nsw1", num_households=n)
        days, _ = p5.split(env, 3)
        static = household_static(env)
        res = {}
        ts = []
        for d in days:
            obs = env.reset(seed=p5.TEST_SEED, day=d)
            done = False
            while not done:
                t0 = time.perf_counter()
                act = pol.act(obs, static)
                ts.append(time.perf_counter() - t0)
                obs, _, done, _ = env.step(act)
        res["proposed"] = 1000 * float(np.median(ts))
        for h in (6, 12, 24):
            mpc, ts = RecedingHorizonMPC(h), []
            for d in days:
                env.reset(seed=p5.TEST_SEED, day=d)
                mpc.reset(env)
                done = False
                while not done:
                    t0 = time.perf_counter()
                    act = mpc.act(env)
                    ts.append(time.perf_counter() - t0)
                    _, _, done, _ = env.step(act)
            res[f"mpc_h{h}"] = 1000 * float(np.median(ts))
        out["ms_per_step"][str(n)] = res
        print(n, {k: round(v, 2) for k, v in res.items()}, flush=True)
    (p5.OUT / "phase7_timing.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
