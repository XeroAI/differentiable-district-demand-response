"""Savings capture as a function of the forecast error (multiples of the default error model).

The proposed controllers are not retrained; MPC uses the forecasts with the changed error.
Writes results/v2/phase5_forecast_<track>.json and figures/fig_v2_forecast.png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_phase5_robustness as p5  # noqa: E402
from hybrid_dr.baselines.v2_controllers import RecedingHorizonMPC  # noqa: E402
from hybrid_dr.env.district_env_v2 import EnvV2Config  # noqa: E402

D = EnvV2Config()
MULT = (0.0, 0.5, 1.0, 2.0, 3.0)
NAMES = {"synthetic": "Synthetic prices", "real_nsw1": "Historical NSW1 prices"}


def main() -> None:
    res = {}
    for track in p5.TRACKS:
        f = p5.OUT / f"phase5_forecast_{track}.json"
        r = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        for m in MULT:
            if str(m) in r:
                continue
            env = p5.make_env(track, price_fc_sigma=m * D.price_fc_sigma, pv_fc_sigma=m * D.pv_fc_sigma,
                              load_fc_sigma=m * D.load_fc_sigma)
            days, _ = p5.split(env)
            c = p5.costs(env, days, p5.policies(track), [RecedingHorizonMPC(12), RecedingHorizonMPC(24)])
            r[str(m)] = p5.summarise(c)
            print(track, m, {k: round(v, 4) for k, v in r[str(m)].items() if k != "proposed"}, flush=True)
            f.write_text(json.dumps(r, indent=2), encoding="utf-8")
        res[track] = r
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, t in zip(axes, p5.TRACKS):
        r = res[t]
        for key, lab, col, ls in (("proposed_mean", "Proposed", "#1f4e79", "-"), ("mpc_h24", "MPC, 12 h", "#c45911", "-"),
                                  ("mpc_h12", "MPC, 6 h", "#c45911", "--")):
            ax.plot(MULT, [100 * r[str(m)][key] for m in MULT], color=col, ls=ls, marker="o", ms=3, lw=1.2, label=lab)
        ax.set_xlabel("Forecast error (multiple of default)")
        ax.set_xticks(MULT)
        ax.text(0.02, 1.02, NAMES[t], transform=ax.transAxes, fontsize=9)
    axes[0].set_ylabel("Savings captured (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(p5.ROOT / "figures" / "fig_v2_forecast.png", dpi=300)


if __name__ == "__main__":
    main()
