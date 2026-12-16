"""Phase 6: analyses of the trained controllers for the manuscript (no training).

Writes results/v2/phase6_analysis.json and three figures:
  fig_v2_daily_ratio.png      distribution of the daily bound ratio over the full test period
  fig_v2_signals.png          learned broadcast signals by time of day
  fig_v2_baseline_curves.png  validation savings capture of the model-free baselines during training

Parts of the JSON:
  daily      per-day statistics on the full test period (needs phase5_full_<track>.json)
  decomp     energy cost / demand charge / peak / export per controller on the 30 test days
  assets     LP optimum with battery only, deferral only, and both
  signals    statistics of the broadcast signals of the trained controllers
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
(ROOT / "figures").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.baselines.v2_controllers import RecedingHorizonMPC, RuleBased, SelfConsumption  # noqa: E402
from hybrid_dr.env.district_env_v2 import DistrictEnvV2, EnvV2Config  # noqa: E402
from hybrid_dr.learn.bound_guided import DistrictPolicy, household_static  # noqa: E402
from hybrid_dr.optim.district_lp import solve_day  # noqa: E402

V2 = ROOT / "results" / "v2"
FIG = ROOT / "figures"
TRACKS = {"synthetic": ("Synthetic prices", ROOT / "data" / "aemo_nsw_prices.csv"),
          "real_nsw1": ("Historical NSW1 prices", ROOT / "data" / "aemo_nsw1_rrp_30min.csv")}
TEST_SEED = 42
BLUE, ORANGE, GREY, GREEN = "#1f4e79", "#c45911", "#7f7f7f", "#2e7d32"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def make_env(track: str, **kw) -> DistrictEnvV2:
    prices = pd.read_csv(TRACKS[track][1])["price"].to_numpy(dtype=np.float64)
    return DistrictEnvV2(prices, EnvV2Config(**kw), seed=0)


def test_days(env: DistrictEnvV2, n: int = 30) -> list[int]:
    nd = env.num_days
    return [int(d) for d in np.linspace(int(round(0.8 * nd)), nd - 1, n).round()]


def policies(track: str) -> list[DistrictPolicy]:
    files = sorted(glob.glob(str(V2 / "models" / f"finetune_{track}_e2e_scratch_s?.pt")))
    return [DistrictPolicy.from_blob(torch.load(f)).eval() for f in files]


# --------------------------------------------------------------------------- daily statistics
def daily(track: str) -> dict:
    f = json.loads((V2 / f"phase5_full_{track}.json").read_text(encoding="utf-8"))
    c = {k: np.array(v) for k, v in f["costs"].items()}
    lp, nc = c["lp"], c["no_control"]
    prop = c["proposed"].mean(0)  # mean over seeds, per day
    series = {"self_consumption": c["self_consumption"], "mpc_h6": c["mpc_h6"], "mpc_h12": c["mpc_h12"],
              "mpc_h24": c["mpc_h24"], "proposed": prop}
    out: dict = {"n_days": int(lp.size), "controllers": {}}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, lp.size, size=(5000, lp.size))

    def cap(x, ix=slice(None)):
        return (nc[ix].sum(-1) - x[ix].sum(-1)) / (nc[ix].sum(-1) - lp[ix].sum(-1))

    for k, x in series.items():
        rho = x / lp
        boot = cap(x, idx)
        out["controllers"][k] = {
            "capture": float(cap(x)), "capture_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "rho_median": float(np.median(rho)), "rho_p90": float(np.percentile(rho, 90)), "rho_max": float(rho.max()),
            "excess_cost_mean": float((x - lp).mean()),
        }
        if k != "proposed":
            diff = cap(prop, idx) - boot
            out["controllers"][k]["proposed_minus_this_ci"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
            out["controllers"][k]["proposed_minus_this"] = float(cap(prop) - cap(x))
            out["controllers"][k]["days_proposed_cheaper"] = float(np.mean(prop < x))
    out["rho_series"] = {k: (x / lp).tolist() for k, x in series.items()}
    return out


def fig_daily(res: dict) -> None:
    order = [("Self-consumption", "self_consumption", ORANGE), ("MPC, 3 h", "mpc_h6", ORANGE), ("MPC, 6 h", "mpc_h12", ORANGE),
             ("MPC, 12 h", "mpc_h24", ORANGE), ("Proposed", "proposed", BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, t in zip(axes, TRACKS):
        data = [np.array(res[t]["rho_series"][k]) for _, k, _ in order]
        bp = ax.boxplot(data, vert=False, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.6,
                        medianprops={"color": "black", "lw": 1.0})
        for patch, (_, _, col) in zip(bp["boxes"], order):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
        ax.set_yticks(range(1, len(order) + 1))
        ax.set_yticklabels([lab for lab, *_ in order] if ax is axes[0] else [])
        ax.axvline(1.0, color=GREY, lw=0.8, ls="--")
        ax.set_xlabel(r"Daily bound ratio $C/C^{\star}$")
        ax.text(0.02, 1.02, f"{TRACKS[t][0]} ({res[t]['n_days']} days)", transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig_v2_daily_ratio.png", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- decomposition, signals
def rollout(env, act_fn, day: int) -> dict:
    obs = env.reset(seed=TEST_SEED, day=day)
    done = False
    while not done:
        obs, _, done, _ = env.step(act_fn(obs))
    s = env.episode_summary()
    s["alpha"], s["beta"] = list(env.log["alpha"]), list(env.log["beta"])
    return s


KEYS = ("system_cost", "energy_cost", "peak_cost", "terminal_credit", "peak_kw", "import_kwh", "export_kwh")


def decomp_and_signals(track: str) -> tuple[dict, dict]:
    env = make_env(track)
    days = test_days(env)
    c = env.cfg
    rows: dict[str, dict] = {}
    lp = {k: [] for k in KEYS}
    price, netload = [], []
    for d in days:
        env.reset(seed=TEST_SEED, day=d)
        price.append(env.day_prices.copy())
        netload.append((env.load - env.pv).sum(0))
        sol = solve_day(env)
        G = np.asarray(sol["G"])
        soc = np.asarray(sol["soc"])
        e = float((env.day_prices * G).sum() * c.dt_h / 1000.0)
        pk = float(G.max())
        lp["system_cost"].append(float(sol["system_cost"]))
        lp["energy_cost"].append(e)
        lp["peak_cost"].append(c.demand_charge_aud_per_kw_day * pk)
        lp["terminal_credit"].append(e + c.demand_charge_aud_per_kw_day * pk - float(sol["system_cost"]))
        lp["peak_kw"].append(pk)
        lp["import_kwh"].append(float(G.sum() * c.dt_h))
        lp["export_kwh"].append(float("nan"))
        del soc
    rows["lp"] = {k: float(np.mean(v)) for k, v in lp.items()}
    idle = [np.zeros(2)] + [np.array([0.0, -1.0, -1.0]) for _ in range(env.N)]
    classical = {"no_control": None, "self_consumption": SelfConsumption(), "rbc": RuleBased(),
                 "mpc_h6": RecedingHorizonMPC(6), "mpc_h12": RecedingHorizonMPC(12), "mpc_h24": RecedingHorizonMPC(24)}
    for name, ctrl in classical.items():
        acc = {k: [] for k in KEYS}
        for d in days:
            if ctrl is None:
                s = rollout(env, lambda obs: idle, d)
            else:
                env.reset(seed=TEST_SEED, day=d)
                ctrl.reset(env)
                done = False
                while not done:
                    _, _, done, _ = env.step(ctrl.act(env))
                s = env.episode_summary()
            for k in KEYS:
                acc[k].append(s[k])
        rows[name] = {k: float(np.mean(v)) for k, v in acc.items()}
    static = household_static(env)
    per_seed, alpha, beta = [], [], []
    for pol in policies(track):
        acc = {k: [] for k in KEYS}
        a_s, b_s = [], []
        for d in days:
            s = rollout(env, lambda obs, p=pol: p.act(obs, static), d)
            for k in KEYS:
                acc[k].append(s[k])
            a_s.append(s["alpha"])
            b_s.append(s["beta"])
        per_seed.append({k: float(np.mean(v)) for k, v in acc.items()})
        alpha.append(a_s)
        beta.append(b_s)
    rows["proposed"] = {k: float(np.mean([p[k] for p in per_seed])) for k in KEYS}
    alpha, beta = np.array(alpha), np.array(beta)  # seeds x days x T
    price, netload = np.array(price), np.array(netload)
    lp_feat = np.log1p(price / 50.0)

    def corr(sig, ref):
        return [float(np.corrcoef(sig[k].ravel(), ref.ravel())[0, 1]) for k in range(sig.shape[0])]

    signals = {
        "alpha_profile": alpha.mean(1).tolist(), "beta_profile": beta.mean(1).tolist(),
        "price_profile": price.mean(0).tolist(), "netload_profile": netload.mean(0).tolist(),
        "alpha_std_within_day": [float(alpha[k].std(1).mean()) for k in range(alpha.shape[0])],
        "beta_std_within_day": [float(beta[k].std(1).mean()) for k in range(beta.shape[0])],
        "corr_alpha_price": corr(alpha, lp_feat), "corr_beta_price": corr(beta, lp_feat),
        "corr_alpha_netload": corr(alpha, netload), "corr_beta_netload": corr(beta, netload),
        "alpha_range": [float(alpha.min()), float(alpha.max())], "beta_range": [float(beta.min()), float(beta.max())],
    }
    return rows, signals


def fig_signals(res: dict) -> None:
    h = (np.arange(48) + 0.5) * 0.5
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 4.6), sharex=True)
    for j, t in enumerate(TRACKS):
        s = res[t]
        axes[0, j].step(h, s["price_profile"], where="mid", color="black", lw=1.0)
        axes[0, j].text(0.02, 1.04, TRACKS[t][0], transform=axes[0, j].transAxes, fontsize=9)
        for k, prof in enumerate(s["alpha_profile"]):
            axes[1, j].plot(h, prof, color=BLUE, lw=0.7, alpha=0.6)
            axes[2, j].plot(h, s["beta_profile"][k], color=ORANGE, lw=0.7, alpha=0.6)
        axes[1, j].set_ylim(0.68, 1.32)
        axes[2, j].set_ylim(-0.03, 1.03)
        axes[2, j].set_xlabel("Hour of day")
        axes[2, j].set_xlim(0, 24)
        axes[2, j].set_xticks(range(0, 25, 4))
    axes[0, 0].set_ylabel("Mean price\n(AUD/MWh)")
    axes[1, 0].set_ylabel(r"Price multiplier $\alpha_t$")
    axes[2, 0].set_ylabel(r"Incentive rate $\beta_t$")
    fig.tight_layout()
    fig.savefig(FIG / "fig_v2_signals.png", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- assets
def assets(track: str) -> dict:
    out = {}
    variants = {"both": {}, "battery_only": {"flex_share_lo": 0.0, "flex_share_hi": 0.0},
                "deferral_only": {"ess_max_power_kw": 0.0}}
    nc = None
    for name, kw in variants.items():
        env = make_env(track, **kw)
        lp, base = [], []
        idle = [np.zeros(2)] + [np.array([0.0, -1.0, -1.0]) for _ in range(env.N)]
        for d in test_days(env):
            env.reset(seed=TEST_SEED, day=d)
            lp.append(float(solve_day(env)["system_cost"]))
            done = False
            while not done:
                _, _, done, _ = env.step(idle)
            base.append(env.episode_summary()["system_cost"])
        out[name] = {"lp_cost_mean": float(np.mean(lp)), "no_control_cost_mean": float(np.mean(base))}
        nc = nc if nc is not None else float(np.mean(base))
    full = nc - out["both"]["lp_cost_mean"]
    for name in variants:
        out[name]["share_of_achievable_savings"] = float((out[name]["no_control_cost_mean"] - out[name]["lp_cost_mean"]) / full)
    return out


# --------------------------------------------------------------------------- baseline curves
def fig_baseline_curves() -> None:
    algos = [("DDPG", "ddpg", GREY, "-"), ("MADDPG", "maddpg", ORANGE, "-"),
             ("Attention-MADDPG", "attention_maddpg", GREEN, "-"), ("MAPPO", "mappo", "black", "--")]
    summ = json.loads((V2 / "summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, t in zip(axes, TRACKS):
        for lab, key, col, ls in algos:
            runs = []
            for f in sorted(glob.glob(str(V2 / f"phase4_{t}_{key}_s*.json"))):
                h = json.loads(Path(f).read_text(encoding="utf-8"))["history"]
                runs.append({r["episode"]: 100 * r["val"]["savings_capture_of_sums"] for r in h})
            if not runs:
                continue
            common = sorted(set.intersection(*[set(r) for r in runs]))
            arr = np.array([[r[u] for u in common] for r in runs])
            ax.plot(common, arr.mean(0), color=col, ls=ls, lw=1.2, label=f"{lab} ($n$={len(runs)})")
            ax.fill_between(common, arr.min(0), arr.max(0), color=col, alpha=0.15, lw=0)
        ax.axhline(100 * summ[t]["rows"]["Proposed"]["capture"]["mean"], color=BLUE, lw=1.2, ls=":",
                   label="Proposed (test)")
        ax.set_xscale("log")
        ax.set_ylim(-60, 100)
        ax.set_xlabel("Training episodes (days)")
        ax.text(0.02, 1.02, TRACKS[t][0], transform=ax.transAxes, fontsize=9)
    axes[0].set_ylabel("Validation savings captured (%)")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_v2_baseline_curves.png", dpi=300)
    plt.close(fig)


def main() -> None:
    out_file = V2 / "phase6_analysis.json"
    res = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
    for part in ("daily", "decomp", "signals", "assets"):
        res.setdefault(part, {})
    for t in TRACKS:
        if t not in res["daily"]:
            res["daily"][t] = daily(t)
        if t not in res["decomp"]:
            res["decomp"][t], res["signals"][t] = decomp_and_signals(t)
            out_file.write_text(json.dumps(res), encoding="utf-8")
        if t not in res["assets"]:
            res["assets"][t] = assets(t)
        out_file.write_text(json.dumps(res), encoding="utf-8")
        print(t, "done", flush=True)
    fig_daily(res["daily"])
    fig_signals(res["signals"])
    fig_baseline_curves()
    for t in TRACKS:
        print(f"\n== {t}")
        for k, v in res["daily"][t]["controllers"].items():
            print("daily ", k, {a: (round(b, 4) if isinstance(b, float) else [round(x, 4) for x in b]) for a, b in v.items()})
        for k, v in res["decomp"][t].items():
            print("decomp", f"{k:17s}", {a: round(b, 2) for a, b in v.items()})
        print("assets", {k: round(v["share_of_achievable_savings"], 3) for k, v in res["assets"][t].items()})
        s = res["signals"][t]
        for k in ("corr_alpha_price", "corr_beta_price", "corr_alpha_netload", "corr_beta_netload",
                  "alpha_std_within_day", "beta_std_within_day"):
            print("signal", k, [round(x, 2) for x in s[k]])
        print("signal ranges", s["alpha_range"], s["beta_range"])


if __name__ == "__main__":
    main()
