"""Collect version-2 results into one summary (results/v2/summary.json and a printed table).

Savings capture = (no-control cost - cost) / (no-control cost - LP optimum) on the held-out test days.
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "v2"
TRACKS = ("synthetic", "real_nsw1")
LEARNED = [
    ("MAPPO", "phase4_{t}_mappo_s*.json"),
    ("DDPG", "phase4_{t}_ddpg_s*.json"),
    ("MADDPG", "phase4_{t}_maddpg_s*.json"),
    ("Attention-MADDPG", "phase4_{t}_attention_maddpg_s*.json"),
    ("Imitation of LP only", "phase2_{t}_lp_s*.json"),
    ("Proposed (no signals)", "phase3_{t}_none_scratch_s?.json"),
    ("Proposed (no signals), LP warm start", "phase3_{t}_none_distilled_s?.json"),
    ("Proposed, LP warm start", "phase3_{t}_lp_distilled_s?.json"),
    ("Proposed", "phase3_{t}_e2e_scratch_s?.json"),
]


def stats(vals: list[float]) -> dict[str, float]:
    v = np.asarray(vals, dtype=float)
    return {"n": int(v.size), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max())}


def main() -> None:
    summary: dict = {}
    for t in TRACKS:
        base = json.loads((OUT / "phase0_baselines.json").read_text(encoding="utf-8"))["tracks"][t]
        rows = {}
        for name, m in base["controllers"].items():
            rows[name] = {"capture": stats([m["savings_capture_of_sums"]]), "rho": stats([m["rho_of_sums"]]),
                          "cost": stats([m["cost_mean"]])}
        for label, pat in LEARNED:
            files = sorted(glob.glob(str(OUT / pat.format(t=t))))
            if not files:
                continue
            tests = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
            rows[label] = {
                "capture": stats([r["test"]["savings_capture_of_sums"] for r in tests]),
                "rho": stats([r["test"]["rho_of_sums"] for r in tests]),
                "cost": stats([r["test"]["cost_mean"] for r in tests]),
                "min_margin_over_lp": float(min(r["test"]["min_margin_over_lp"] for r in tests)),
                "budget": sorted({str(r["args"].get("episodes", r["args"].get("updates", ""))) for r in tests}),
            }
        summary[t] = {"lp_cost_mean": base["lp_cost_mean"], "rows": rows}
        print(f"\n== {t} (LP optimum {base['lp_cost_mean']:.2f} AUD/day) ==")
        for k, r in rows.items():
            c, rho = r["capture"], r["rho"]
            print(f"{k:38s} n={c['n']:2d}  capture {100 * c['mean']:6.1f} +- {100 * c['sd']:4.1f}   "
                  f"rho {rho['mean']:.3f}   cost {r['cost']['mean']:.2f}")
    sens = []
    for f in sorted(glob.glob(str(OUT / "phase3_*_N*_dc*.json"))):
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        m = re.search(r"phase3_(.+?)_e2e.*_N(\d+)_dc([\d.]+)\.json", f)
        sens.append({"track": m.group(1), "households": int(m.group(2)), "demand_charge": float(m.group(3)),
                     "proposed": r["test"]["savings_capture_of_sums"], **r["baseline_savings_capture"]})
    if sens:
        print("\n== sensitivity (savings capture) ==")
        for s in sens:
            print("  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()))
    summary["sensitivity"] = sens
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
