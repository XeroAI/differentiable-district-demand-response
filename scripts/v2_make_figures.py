"""Figures for the version-2 results (written to manuscript/IET_smart_grid/figures).

  fig_v2_comparison.png       savings capture of every controller on both price tracks
  fig_v2_training_curves.png  validation savings capture during training (random init vs LP warm start)
  fig_v2_example_day.png      one held-out day: district import and mean state of charge
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.baselines.v2_controllers import RecedingHorizonMPC  # noqa: E402
from hybrid_dr.env.district_env_v2 import DistrictEnvV2, EnvV2Config  # noqa: E402
from hybrid_dr.learn.bound_guided import DistrictPolicy, household_static  # noqa: E402
from hybrid_dr.optim.district_lp import solve_day  # noqa: E402

V2 = ROOT / "results" / "v2"
FIG = ROOT / "figures"
TRACKS = {"synthetic": ("Synthetic prices", ROOT / "data" / "aemo_nsw_prices.csv"),
          "real_nsw1": ("Historical NSW1 prices", ROOT / "data" / "aemo_nsw1_rrp_30min.csv")}
BLUE, ORANGE, GREY, GREEN = "#1f4e79", "#c45911", "#7f7f7f", "#2e7d32"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

ROWS = [  # (label, summary key, colour)
    ("MAPPO", "MAPPO", GREY), ("DDPG", "DDPG", GREY), ("MADDPG", "MADDPG", GREY),
    ("Attention-MADDPG", "Attention-MADDPG", GREY),
    ("Rule-based", "rbc", ORANGE), ("Self-consumption", "self_consumption", ORANGE),
    ("MPC, 3 h", "mpc_h6", ORANGE), ("MPC, 6 h", "mpc_h12", ORANGE), ("MPC, 12 h", "mpc_h24", ORANGE),
    ("Proposed", "Proposed", BLUE),
]


def comparison() -> None:
    summary = json.loads((V2 / "summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, (track, (title, _)) in zip(axes, TRACKS.items()):
        rows = summary[track]["rows"]
        have = [(lab, rows[k]["capture"], col) for lab, k, col in ROWS if k in rows]
        y = np.arange(len(have))
        mean = np.array([100 * c["mean"] for _, c, _ in have])
        lo = np.array([100 * (c["mean"] - c["min"]) for _, c, _ in have])
        hi = np.array([100 * (c["max"] - c["mean"]) for _, c, _ in have])
        ax.barh(y, mean, xerr=[lo, hi], color=[c for *_, c in have], height=0.7,
                error_kw={"elinewidth": 0.8, "capsize": 2})
        for yi, m in zip(y, mean + hi):
            ax.text(max(m, 0) + 2.5, yi, f"{mean[yi]:.0f}", va="center", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels([lab for lab, *_ in have])
        ax.set_xlim(min(0, mean.min() - 5), 108)
        ax.set_xlabel("Savings captured (%)")
        ax.text(0.02, 1.02, title, transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_v2_comparison.png", dpi=300)
    plt.close(fig)


def training_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, (track, (title, _)) in zip(axes, TRACKS.items()):
        for pat, col, lab in ((f"phase3_{track}_e2e_scratch_s?.json", BLUE, "Random initialisation"),
                              (f"phase3_{track}_lp_distilled_s?.json", ORANGE, "LP warm start")):
            runs = []
            for f in sorted(glob.glob(str(V2 / pat))):
                h = json.loads(Path(f).read_text(encoding="utf-8"))["history"]
                runs.append({r["update"]: 100 * r["val"]["savings_capture_of_sums"] for r in h})
            common = sorted(set.intersection(*[set(r) for r in runs]))
            arr = np.array([[r[u] for u in common] for r in runs])
            ax.plot(common, arr.mean(0), color=col, lw=1.4, label=f"{lab} ($n$={len(runs)})")
            ax.fill_between(common, arr.min(0), arr.max(0), color=col, alpha=0.2, lw=0)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Gradient updates")
        ax.text(0.02, 1.02, title, transform=ax.transAxes, fontsize=9)
    axes[0].set_ylabel("Validation savings captured (%)")
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_v2_training_curves.png", dpi=300)
    plt.close(fig)


def example_day(track: str = "real_nsw1", seed: int = 42) -> None:
    prices = pd.read_csv(TRACKS[track][1])["price"].to_numpy(dtype=np.float64)
    env = DistrictEnvV2(prices, EnvV2Config(), seed=seed)
    res = json.loads((V2 / f"phase3_{track}_e2e_scratch_s0.json").read_text(encoding="utf-8"))
    day = res["test_days"][len(res["test_days"]) // 2]
    policy = DistrictPolicy.from_blob(torch.load(V2 / "models" / f"finetune_{track}_e2e_scratch_s0.pt"))
    h = (np.arange(48) + 0.5) * 0.5
    traces = {}
    env.reset(seed=seed, day=day)
    sol = solve_day(env)
    traces["Perfect-foresight LP"] = (sol["G"], sol["soc"].mean(0)[:-1], GREY, "--")
    mpc = RecedingHorizonMPC(12)
    env.reset(seed=seed, day=day)
    mpc.reset(env)
    soc, done = [], False
    while not done:
        soc.append(env.soc.mean())
        _, _, done, _ = env.step(mpc.act(env))
    traces["MPC, 6 h"] = (np.array(env.log["G"]), np.array(soc), ORANGE, "-")
    obs = env.reset(seed=seed, day=day)
    static = household_static(env)
    soc, done = [], False
    while not done:
        soc.append(env.soc.mean())
        obs, _, done, _ = env.step(policy.act(obs, static))
    traces["Proposed"] = (np.array(env.log["G"]), np.array(soc), BLUE, "-")

    fig, axes = plt.subplots(3, 1, figsize=(3.5, 5.2), sharex=True)
    axes[0].step(h, env.day_prices, where="mid", color="black", lw=1.0)
    axes[0].set_ylabel("Price (AUD/MWh)")
    for name, (G, s, col, ls) in traces.items():
        axes[1].step(h, G, where="mid", color=col, ls=ls, lw=1.2, label=name)
        axes[2].plot(h, s, color=col, ls=ls, lw=1.2)
    axes[1].set_ylabel("District import (kW)")
    axes[2].set_ylabel("Mean storage (kWh)")
    axes[2].set_xlabel("Hour of day")
    axes[2].set_xlim(0, 24)
    axes[2].set_xticks(range(0, 25, 4))
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, fontsize=7, ncol=3, loc="upper center",
               columnspacing=1.0, handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "fig_v2_example_day.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    comparison()
    training_curves()
    example_day()
    print("figures written to", FIG)
