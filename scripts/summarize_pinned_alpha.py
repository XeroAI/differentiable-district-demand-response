#!/usr/bin/env python
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from path2_common import boot_iqm, write_json  # noqa: E402

p = ROOT / "results/path2/c4/settlement_results_pinned_alpha1.0.json"
d = json.loads(p.read_text(encoding="utf-8"))
lines = [
    "# Pinned-alpha=1.0 settlement summary (final)",
    "",
    f"- seeds: {d.get('seeds')}",
    f"- n_hybrid_cells: {len(d.get('cells') or [])}",
    f"- n_dr_matrix_cells: {len(d.get('dr_matrix_cells') or [])}",
    "",
    "## Hybrid aggregates",
    "",
]
for ref in ["running_peak", "fixed_cbl", "high_4_of_5"]:
    rows = [c for c in d["cells"] if c["incentive_ref"] == ref]
    cw = np.array([c["wholesale_cost"] for c in rows], float)
    b = np.array([c["beta_mean"] for c in rows], float)
    inc = np.array([c["incentive_paid"] for c in rows], float)
    s = boot_iqm(cw)
    lines.append(
        f"- `{ref}`: Cw IQM={s['iqm']:.2f} CI=[{s['iqm_boot_lo']:.2f},{s['iqm_boot_hi']:.2f}]; "
        f"beta_mean={float(b.mean()):.4f} beta_iqm={boot_iqm(b)['iqm']:.4f}; "
        f"inc_mean={float(inc.mean()):.2f}"
    )
lines.extend(["", "## Hybrid vs price-only", ""])
hvp = d.get("hybrid_vs_price_only") or {}
for ref, row in hvp.items():
    gs = row.get("gap_stats") or {}
    lines.append(
        f"- `{ref}`: hybrid_wins={row.get('hybrid_wins')} "
        f"price_wins={row.get('price_only_wins')} "
        f"gap_iqm={gs.get('iqm')} CI=[{gs.get('iqm_boot_lo')},{gs.get('iqm_boot_hi')}]"
    )
out = ROOT / "results/path2/c4/pinned_alpha_summary.md"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(out.read_text(encoding="utf-8").encode("ascii", "replace").decode("ascii"))
