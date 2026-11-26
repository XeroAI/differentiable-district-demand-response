#!/usr/bin/env python
"""Summarize Tier-2B budget-balanced C4 JSON for manuscript table rows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from path2_common import boot_iqm  # noqa: E402

p = ROOT / "results/path2/c4/settlement_results_budget_balanced.json"
if not p.exists():
    print("MISSING", p)
    sys.exit(1)

d = json.loads(p.read_text(encoding="utf-8"))
cells = d.get("cells") or []
dr = d.get("dr_matrix_cells") or []
refs = d.get("incentive_refs") or ["running_peak", "fixed_cbl", "high_4_of_5"]
hvp = d.get("hybrid_vs_price_only") or {}

print("hybrid_cells", len(cells), "dr_cells", len(dr))
print("progress", d.get("progress"))

for ref in refs:
    rows = [c for c in cells if c.get("incentive_ref") == ref]
    if not rows:
        print(ref, "no hybrid rows")
        continue
    cw = np.array([float(r.get("wholesale_cost", r.get("total_cost"))) for r in rows])
    a = np.mean([float(r.get("alpha_mean", np.nan)) for r in rows])
    b = np.mean([float(r.get("beta_mean", np.nan)) for r in rows])
    st = boot_iqm(cw)
    print(
        f"{ref}: n={len(rows)} Cw_iqm={st['iqm']:.2f} "
        f"[{st['iqm_boot_lo']:.2f},{st['iqm_boot_hi']:.2f}] "
        f"alpha={a:.3f} beta={b:.3f}"
    )

print("\nhybrid_vs_price:")
for ref, blk in hvp.items():
    print(
        ref,
        "hw",
        blk.get("hybrid_wins"),
        "pw",
        blk.get("price_only_wins"),
        "gap",
        blk.get("gap_iqm"),
        blk.get("gap_ci"),
    )

out = ROOT / "results/path2/c4/budget_balanced_summary.md"
lines = ["# Budget-balanced C4 summary", ""]
for ref in refs:
    rows = [c for c in cells if c.get("incentive_ref") == ref]
    if not rows:
        continue
    cw = np.array([float(r.get("wholesale_cost", r.get("total_cost"))) for r in rows])
    a = float(np.mean([float(r.get("alpha_mean", np.nan)) for r in rows]))
    b = float(np.mean([float(r.get("beta_mean", np.nan)) for r in rows]))
    st = boot_iqm(cw)
    gap = (hvp.get(ref) or {}).get("gap_iqm")
    lines.append(
        f"- `{ref}`: Cw IQM {st['iqm']:.2f}, "
        f"alpha={a:.3f}, beta={b:.3f}, hyb-price gap={gap}"
    )
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Wrote", out)
