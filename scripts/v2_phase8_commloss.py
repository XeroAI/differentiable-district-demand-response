"""Two evaluation-only analyses of the ten trained controllers (no retraining).

1. Loss of the broadcast: at every step each household independently misses the broadcast with
   probability p and then keeps the last signal it received (zero, the value at the start of a
   day, if none was received yet).  p = 1 means that no signal is ever received.
2. Day types: the days of the full test period (results of v2_phase5_robustness.py --parts full)
   grouped into thirds by the spread (max - min) of the day's price.

Writes results/v2/phase8_commloss.json and figures/fig_v2_commloss.png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_phase5_robustness as p5  # noqa: E402
from hybrid_dr.learn.bound_guided import HH_LOCAL, household_static  # noqa: E402
from hybrid_dr.optim.district_lp import solve_day  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROBS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
PRICE_FILES = {"synthetic": "aemo_nsw_prices.csv", "real_nsw1": "aemo_nsw1_rrp_30min.csv"}


def comm_loss(track: str, pols=None) -> dict:
    env = p5.make_env(track)
    days, _ = p5.split(env)
    static = household_static(env)
    idle = [np.zeros(2)] + [np.array([0.0, -1.0, -1.0]) for _ in range(env.N)]
    pols = pols or p5.policies(track)
    lp, nc = [], []
    cost = {p: [[] for _ in pols] for p in PROBS}
    for d in days:
        env.reset(seed=p5.TEST_SEED, day=d)
        lp.append(float(solve_day(env)["system_cost"]))
        done = False
        while not done:
            _, _, done, _ = env.step(idle)
        nc.append(env.episode_summary()["system_cost"])
        for k, pol in enumerate(pols):
            for p in PROBS:
                rng = np.random.default_rng(10_000 * d + 100 * k + int(100 * p))
                obs = env.reset(seed=p5.TEST_SEED, day=d)
                held = np.zeros((env.N, 2), dtype=np.float32)
                done = False
                while not done:
                    lost = rng.random(env.N) < p
                    for i in range(env.N):
                        if lost[i]:
                            obs[1 + i] = obs[1 + i].copy()
                            obs[1 + i][HH_LOCAL:HH_LOCAL + 2] = held[i]
                        else:
                            held[i] = obs[1 + i][HH_LOCAL:HH_LOCAL + 2]
                    obs, _, done, _ = env.step(pol.act(obs, static))
                cost[p][k].append(env.episode_summary()["system_cost"])
        print(track, "day", d, flush=True)
    lp, nc = np.array(lp), np.array(nc)
    out = {}
    for p in PROBS:
        cap = [(nc.sum() - np.sum(x)) / (nc.sum() - lp.sum()) for x in cost[p]]
        out[str(p)] = {"mean": float(np.mean(cap)), "sd": float(np.std(cap, ddof=1)) if len(cap) > 1 else 0.0,
                       "min": float(np.min(cap)),
                       "min_margin_over_lp": float(min((np.array(x) - lp).min() for x in cost[p]))}
        print(track, p, json.dumps(out[str(p)]), flush=True)
    return out


def day_types(track: str) -> dict:
    full = json.loads((p5.OUT / f"phase5_full_{track}.json").read_text(encoding="utf-8"))
    x = pd.read_csv(ROOT / "data" / PRICE_FILES[track])["price"].to_numpy(dtype=float)
    x = x[: len(x) // 48 * 48].reshape(-1, 48)
    days = np.array(full["days"])
    spread = x[days].max(1) - x[days].min(1)
    c = {k: np.array(v) for k, v in full["costs"].items()}
    c["proposed"] = c["proposed"].mean(0)
    order = np.argsort(spread)
    groups = np.array_split(order, 3)
    out = []
    for g in groups:
        den = c["no_control"][g].sum() - c["lp"][g].sum()
        row = {"days": int(len(g)), "spread_min": float(spread[g].min()), "spread_max": float(spread[g].max()),
               "no_control_cost": float(c["no_control"][g].mean()), "lp_cost": float(c["lp"][g].mean()),
               "share_of_achievable_savings": float(den / (c["no_control"].sum() - c["lp"].sum()))}
        for k in ("self_consumption", "mpc_h6", "mpc_h12", "mpc_h24", "proposed"):
            row[k] = float((c["no_control"][g].sum() - c[k][g].sum()) / den)
        out.append(row)
        print(track, json.dumps(row), flush=True)
    return out


def weekly(track: str) -> dict:
    """Savings capture in consecutive blocks of seven days of the full test period."""
    full = json.loads((p5.OUT / f"phase5_full_{track}.json").read_text(encoding="utf-8"))
    c = {k: np.array(v) for k, v in full["costs"].items()}
    c["proposed"] = c["proposed"].mean(0)
    nw = len(full["days"]) // 7
    out = {"weeks": nw}
    for k in ("self_consumption", "mpc_h6", "mpc_h12", "mpc_h24", "proposed"):
        out[k] = [float((c["no_control"][7 * w:7 * w + 7].sum() - c[k][7 * w:7 * w + 7].sum())
                        / (c["no_control"][7 * w:7 * w + 7].sum() - c["lp"][7 * w:7 * w + 7].sum())) for w in range(nw)]
    out["weeks_proposed_above_mpc_h12"] = int(np.sum(np.array(out["proposed"]) > np.array(out["mpc_h12"])))
    out["weeks_proposed_above_mpc_h24"] = int(np.sum(np.array(out["proposed"]) > np.array(out["mpc_h24"])))
    for k in ("mpc_h6", "mpc_h12", "mpc_h24", "proposed"):
        out[f"{k}_min"], out[f"{k}_max"] = float(min(out[k])), float(max(out[k]))
    # trend of the proposed controller over the test period (points of savings capture per week)
    out["proposed_slope_per_week"] = float(np.polyfit(np.arange(nw), out["proposed"], 1)[0])
    return out


def main() -> None:
    f = p5.OUT / "phase8_commloss.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}  # delete the file to recompute
    if "day_types" not in res:
        res["day_types"] = {t: day_types(t) for t in p5.TRACKS}
    if "comm_loss" not in res:
        res["comm_loss"] = {t: comm_loss(t) for t in p5.TRACKS}
    res["weekly"] = {t: weekly(t) for t in p5.TRACKS}
    if "comm_loss_trained" not in res and all((p5.OUT / "models" / f"finetune_sigdrop_{t}.pt").exists() for t in p5.TRACKS):
        import torch
        from hybrid_dr.learn.bound_guided import DistrictPolicy
        res["comm_loss_trained"] = {
            t: comm_loss(t, [DistrictPolicy.from_blob(torch.load(p5.OUT / "models" / f"finetune_sigdrop_{t}.pt")).eval()])
            for t in p5.TRACKS}
    f.write_text(json.dumps(res, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for a, t, title in zip(ax, p5.TRACKS, ("Synthetic prices", "Historical NSW1 prices")):
        r = res["comm_loss"][t]
        m = np.array([100 * r[str(p)]["mean"] for p in PROBS])
        s = np.array([100 * r[str(p)]["sd"] for p in PROBS])
        a.errorbar([100 * p for p in PROBS], m, yerr=s, color="#1f4e79", marker="o", ms=3, lw=1.2, capsize=2,
                   label="Proposed (mean and s.d. of ten seeds)")
        if "comm_loss_trained" in res:
            q = res["comm_loss_trained"][t]
            a.plot([100 * p for p in PROBS], [100 * q[str(p)]["mean"] for p in PROBS], color="#c55a11", marker="s", ms=3,
                   lw=1.2, ls="--", label="Trained with withheld broadcasts (one seed)")
        a.set_title(title, loc="left", fontsize=9)
        a.set_xlabel("Broadcasts missed by each household (%)")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Savings captured (%)")
    ax[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig_v2_commloss.png", dpi=300)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for a, t, title in zip(ax, p5.TRACKS, ("Synthetic prices", "Historical NSW1 prices")):
        w = res["weekly"][t]
        x = np.arange(1, w["weeks"] + 1)
        a.plot(x, 100 * np.array(w["mpc_h12"]), color="#c55a11", lw=1.0, ls="--", label="MPC, 6 h")
        a.plot(x, 100 * np.array(w["mpc_h24"]), color="#c55a11", lw=1.0, label="MPC, 12 h")
        a.plot(x, 100 * np.array(w["proposed"]), color="#1f4e79", lw=1.4, label="Proposed")
        a.set_title(title, loc="left", fontsize=9)
        a.set_xlabel("Week of the test period")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Savings captured (%)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(ROOT / "figures/fig_v2_weekly.png", dpi=300)


if __name__ == "__main__":
    main()
