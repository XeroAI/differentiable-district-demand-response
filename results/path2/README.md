# Path-2 evaluation freeze (C1–C4)

Final frozen JSON artefacts for the accounting-aware evaluation campaigns reported in the paper (wholesale / logged primary tables only; quick and superseded intermediates are omitted).

## Campaigns

| Study | JSON (final) | Description |
|-------|----------------|-------------|
| **C1** | `c1/lp_bounds.json`, `c1/rho_tables.json`, `c1/invariants_probe.json`, `c1/same_trace_rho.json`, `c1/same_trace_rho_classical.json`, `c1/defect_injection.json`, `c1/matched_phi_gap.json`, `c1/citylearn_admissibility_probe.json` | Soft unmatched ρ^arch, same-trace wholesale ρ^w, invariants, defect injection, CityLearn probe |
| **C2** | `c2/transfer_results_wholesale.json` | Zero-shot cross-driver transfer on wholesale C^w |
| **C3** | `c3/scaling_results_logged.json`, `c3/scaling_results_wholesale.json` | Attention scaling by household count *N* |
| **C4** | `c4/settlement_results_wholesale.json`, `c4/settlement_results_pinned_alpha1.0.json`, `c4/settlement_results_budget_balanced.json`, `c4/dr_matrix_results_wholesale.json`, `c4/dr_matrix_results_pinned_alpha1.0.json`, `c4/dr_matrix_results_budget_balanced.json` | Settlement references, pinned-α, budget-balanced pilot, hybrid vs price-only |
| **Stats** | `stats/tost_equivalence.json` | TOST equivalence tests for transfer gaps |

Exact numeric claims in the manuscript take precedence if a JSON and the text ever disagree.

## Checkpoints

Policy weights are **not** shipped in this public repository. See [`../../ARTIFACTS.md`](../../ARTIFACTS.md) and [`checkpoints/README.md`](checkpoints/README.md).

## Re-running campaigns

```bash
python scripts/run_path2_c1_admissibility.py
python scripts/run_path2_c1_same_trace_rho.py
python scripts/run_path2_c1_same_trace_classical.py
python scripts/run_path2_c1_defect_injection.py
python scripts/run_path2_citylearn_admissibility_probe.py
python scripts/run_path2_c2_cross_driver.py --eval-only
python scripts/run_path2_c3_attention_scaling.py --ns 3,5,10,20 --seeds 42,7,123,11,22
python scripts/run_path2_c4_settlement.py
```

Evaluation-only and same-trace scripts that reload frozen policies expect weights under `results/path2/checkpoints/` (available on reasonable request).
