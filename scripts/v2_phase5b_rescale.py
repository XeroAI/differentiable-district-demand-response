"""Reduced battery power limit with the household battery action rescaled at deployment.

The trained household network outputs battery power as a fraction of the power limit used in
training (5 kW).  When the installed limit differs and is known (nameplate rating), the fraction
can be rescaled so that the commanded power in kW is unchanged:  u' = clip(u * P_train / P_actual).
Writes results/v2/phase5_rescale_<track>.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_phase5_robustness as p5  # noqa: E402
from hybrid_dr.env.district_env_v2 import EnvV2Config  # noqa: E402
from hybrid_dr.learn.bound_guided import household_static  # noqa: E402
from hybrid_dr.optim.district_lp import solve_day  # noqa: E402

P_TRAIN = EnvV2Config().ess_max_power_kw


def main() -> None:
    for track in p5.TRACKS:
        f = p5.OUT / f"phase5_rescale_{track}.json"
        if f.exists():
            continue
        res = {}
        for frac in (0.6, 0.8):
            env = p5.make_env(track, ess_max_power_kw=frac * P_TRAIN)
            days, _ = p5.split(env)
            static = household_static(env)
            idle = [np.zeros(2)] + [np.array([0.0, -1.0, -1.0]) for _ in range(env.N)]
            lp, nc = [], []
            pols = p5.policies(track)
            cost = {"plain": [[] for _ in pols], "rescaled": [[] for _ in pols]}
            for d in days:
                env.reset(seed=p5.TEST_SEED, day=d)
                lp.append(float(solve_day(env)["system_cost"]))
                done = False
                while not done:
                    _, _, done, _ = env.step(idle)
                nc.append(env.episode_summary()["system_cost"])
                for k, pol in enumerate(pols):
                    for mode in cost:
                        obs = env.reset(seed=p5.TEST_SEED, day=d)
                        done = False
                        while not done:
                            act = pol.act(obs, static)
                            if mode == "rescaled":
                                for a in act[1:]:
                                    a[0] = np.clip(a[0] / frac, -1.0, 1.0)
                            obs, _, done, _ = env.step(act)
                        cost[mode][k].append(env.episode_summary()["system_cost"])
            lp, nc = np.array(lp), np.array(nc)
            out = {}
            for mode, c in cost.items():
                cap = [(nc.sum() - np.sum(x)) / (nc.sum() - lp.sum()) for x in c]
                out[mode] = {"mean": float(np.mean(cap)), "sd": float(np.std(cap, ddof=1)),
                             "min_margin_over_lp": float(min((np.array(x) - lp).min() for x in c))}
            res[f"power_{frac}"] = out
            print(track, frac, json.dumps(out), flush=True)
        f.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
