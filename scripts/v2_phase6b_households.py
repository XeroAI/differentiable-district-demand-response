"""Household-level behaviour of the proposed controller on one held-out day (figure fig_v2_households.png).

Same day, seed and trained controller as fig_v2_example_day.png (historical prices, training seed 0).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_phase6_analysis as a6  # noqa: E402
from hybrid_dr.baselines.v2_controllers import RecedingHorizonMPC  # noqa: E402
from hybrid_dr.learn.bound_guided import DistrictPolicy, household_static  # noqa: E402


def main(track: str = "real_nsw1", seed: int = 42) -> None:
    env = a6.make_env(track)
    res = json.loads((a6.V2 / f"phase3_{track}_e2e_scratch_s0.json").read_text(encoding="utf-8"))
    day = res["test_days"][len(res["test_days"]) // 2]
    policy = DistrictPolicy.from_blob(torch.load(a6.V2 / "models" / f"finetune_{track}_e2e_scratch_s0.pt"))
    h = (np.arange(48) + 0.5) * 0.5
    obs = env.reset(seed=seed, day=day)
    static = household_static(env)
    soc, queue, done = [], [], False
    while not done:
        soc.append(env.soc.copy())
        queue.append(env.queue_kwh().sum())
        obs, _, done, _ = env.step(policy.act(obs, static))
    soc, queue = np.array(soc), np.array(queue)
    net = env.load - env.pv
    mpc = RecedingHorizonMPC(12)
    env.reset(seed=seed, day=day)
    mpc.reset(env)
    q_mpc, done = [], False
    while not done:
        q_mpc.append(env.queue_kwh().sum())
        _, _, done, _ = env.step(mpc.act(env))

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    cols = plt.cm.viridis(np.linspace(0.1, 0.9, env.N))
    for i in range(env.N):
        axes[0].plot(h, net[i], color=cols[i], lw=0.9)
        axes[1].plot(h, soc[:, i], color=cols[i], lw=1.0, label=f"Household {i + 1}")
    axes[0].axhline(0, color=a6.GREY, lw=0.6)
    axes[0].set_ylabel("Load minus PV (kW)")
    axes[1].set_ylabel("Stored energy (kWh)")
    axes[2].plot(h, queue, color=a6.BLUE, lw=1.2, label="Proposed")
    axes[2].plot(h, q_mpc, color=a6.ORANGE, lw=1.2, label="MPC, 6 h")
    axes[2].set_ylabel("Deferral queue (kWh)")
    axes[2].legend(frameon=False, fontsize=7)
    for ax in axes:
        ax.set_xlabel("Hour of day")
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 6))
    fig.tight_layout()
    fig.savefig(a6.FIG / "fig_v2_households.png", dpi=300)
    out = {"day": int(day), "soc_min_end_of_evening": float(soc[40:].min()), "soc_max": soc.max(0).tolist(),
           "queue_max_proposed": float(queue.max()), "queue_max_mpc": float(max(q_mpc)),
           "hour_of_soc_max": (h[soc.argmax(0)]).tolist()}
    (a6.V2 / "phase6b_households.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
