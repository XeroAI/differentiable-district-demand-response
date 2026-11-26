#!/usr/bin/env python
"""Print C3 logged gap table for manuscript update."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = ROOT / "results" / "path2" / "c3" / "scaling_results_logged.json"
d = json.loads(p.read_text(encoding="utf-8"))
print("study:", d.get("study"))
print("progress:", d.get("progress"))
print("n_cells:", len(d["cells"]))
ws = [c for c in d["cells"] if c.get("wholesale_cost") is not None]
print("with_wholesale:", len(ws))
if ws:
    print("source_sample:", ws[0].get("wholesale_cost_source"))
    print("has_train_cost_curve:", sum(1 for c in d["cells"] if c.get("train_cost_curve")))

print("\nGAP TABLE (Attn - MADDPG Cw; negative => attention better)")
print(f"{'key':<22} {'IQM':>8} {'lo':>8} {'hi':>8} {'attn_better':>12}")
for k, v in sorted(d.get("attention_minus_maddpg", {}).items()):
    gs = v.get("gap_stats") or {}
    iqm = gs.get("iqm")
    lo = gs.get("iqm_boot_lo")
    hi = gs.get("iqm_boot_hi")
    ab = v.get("attention_better_count")
    print(f"{k:<22} {iqm:8.3f} {lo:8.3f} {hi:8.3f} {ab}/5")
    for ps in v.get("per_seed") or []:
        print(f"  seed={ps['seed']}: gap={ps['gap']:.3f}")
