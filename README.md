# Accounting-Aware Evaluation of Multi-Agent Reinforcement Learning for Hybrid Price–Incentive Demand Response

This repository contains the code required to reproduce the experiments in the paper.

This paper is submitted to IET Smart Grid.

The contribution is an accounting-aware evaluation protocol for hybrid price–incentive demand response under multi-agent CTDE control (wholesale LP admissibility with \(\rho^{\mathrm{w}}\), cost-basis separation, invariants I1–I4, cross-driver transfer, attention scaling, and settlement stress tests). Controllers such as Attention-MADDPG are experimental vehicles. It is not a state-of-the-art Attention controller claim and not a deployment recommendation for hybrid DR over price-only control.

## 1. Paper

**Title:** Accounting-Aware Evaluation of Multi-Agent Reinforcement Learning for Hybrid Price–Incentive Demand Response  
**Venue:** IET Smart Grid (submitted)  
**Authors:** Adil Afzal, Saleh Alghamdi, Sultan Alahmari, Sultan Almutairi, Muhammad Rizwan, Ovidiu Bagdasar, Natalia Kryvinska  
**Corresponding author:** Adil Afzal (adil@xeroai.com)

## 2. What this repository includes

| File / path | Role |
|-------------|------|
| `src/hybrid_dr/env/` | Corrected-physics residential district hybrid-DR environment (CTDE) |
| `src/hybrid_dr/algorithms/` | Attention-MADDPG, MADDPG, DDPG, MAPPO, replay buffer, checkpoints |
| `src/hybrid_dr/baselines/` | RBC, adaptive heuristic, short-horizon MPC |
| `src/hybrid_dr/data/` | AEMO NSW1 price loader with synthetic fallback |
| `src/hybrid_dr/training/` | Training / evaluation trainer utilities |
| `configs/` | Default and campaign YAML configs |
| `scripts/run_experiment.py` | Main training entry (quick demo or full episodes) |
| `scripts/run_ablations.py` | Ablation / robustness runners |
| `scripts/path2_common.py` | Shared Path-2 helpers |
| `scripts/run_path2_c1_admissibility.py` | Soft unmatched \(\rho^{\mathrm{arch}}\) / LP bounds / invariants |
| `scripts/run_path2_c1_same_trace_rho.py` | Same-trace wholesale \(\rho^{\mathrm{w}}\) on frozen policies |
| `scripts/run_path2_c1_same_trace_classical.py` | Classical baselines on the same LP episodes |
| `scripts/run_path2_c1_defect_injection.py` | Physics / tariff-basis defect injection |
| `scripts/run_path2_citylearn_admissibility_probe.py` | CityLearn v2 schema probe (district LP abstraction) |
| `scripts/run_path2_c2_cross_driver.py` | Zero-shot synthetic \(\leftrightarrow\) real transfer |
| `scripts/run_path2_c3_attention_scaling.py` | Attention scaling by household count \(N\) |
| `scripts/run_path2_c4_settlement.py` | Settlement refs, hybrid vs price-only, pinned-\(\alpha\), budget-balanced pilot |
| `scripts/run_path2_m6_tost.py` | TOST equivalence checks for transfer gaps |
| `scripts/check_gpu.py` | CUDA / device check |
| `data/` | Cached AEMO NSW1 regional reference price CSVs |
| `results/path2/` | Final frozen JSON tables for C1–C4 (see `results/path2/README.md`) |

**Not included:** model weights / checkpoints, figure-generation scripts and manuscript plot assets, a `figures/` folder, quick/intermediate result dumps, and manuscript LaTeX.

## 3. Requirements

Python 3.10+ is recommended. Install:

```bash
pip install -r requirements.txt
```

CPU-only PyTorch is sufficient for small demos. A CUDA GPU is optional and recommended for full multi-seed Path-2 campaigns. CityLearn is optional (used only for the schema probe; the `requirements.txt` marker may skip it on Windows).

```bash
python scripts/check_gpu.py
```

## 4. Data

Public market prices only. Cached series are provided under `data/` for convenience:

- `data/aemo_nsw1_rrp_30min.csv`
- `data/aemo_nsw_prices.csv`

Historical NSW1 regional reference prices are publicly available from the [Australian Energy Market Operator (AEMO)](https://www.aemo.com.au/). Re-download helpers live in `src/hybrid_dr/data/aemo_prices.py`.

CityLearn v2 local-evaluation assets (for the optional schema probe) follow the upstream CityLearn layout and are not redistributed here.

## 5. Protocol (paper default)

- Corrected-physics Suite E district simulator; hybrid price–incentive DR with settlement references \(\{\texttt{running\_peak},\texttt{fixed\_cbl},\texttt{high\_4\_of\_5}\}\)
- Perfect-foresight LP bound at served-energy floor \(\phi=0.90\); primary clearance uses same-trace wholesale \(\rho^{\mathrm{w}}=C^{\mathrm{w}}/\mathrm{LP}\)
- Soft unmatched archival \(\rho^{\mathrm{arch}}\) (retail means vs wholesale LP) is a diagnostic only
- Primary seeds \(n=10\): \(\{11,22,33,42,44,55,66,77,88,99\}\); scaling study uses five seeds \(\{42,7,123,11,22\}\)
- Fixed training budget 200 episodes (unless a campaign YAML overrides); IQM with bootstrap CIs for multi-seed gaps
- Headline Path-2 numbers in the paper use this protocol. Controllers are evaluation vehicles, not a claimed Attention SOTA.

## 6. Reproducing the experiments

From this folder, after dependencies are installed:

```bash
# Quick demo training run
python scripts/run_experiment.py --quick

# C1 — admissibility, same-trace ρ^w, classical baselines, defect injection
python scripts/run_path2_c1_admissibility.py
python scripts/run_path2_c1_same_trace_rho.py
python scripts/run_path2_c1_same_trace_classical.py
python scripts/run_path2_c1_defect_injection.py
python scripts/run_path2_citylearn_admissibility_probe.py

# C2 — cross-driver transfer (eval-only needs checkpoints; see §7)
python scripts/run_path2_c2_cross_driver.py --eval-only
python scripts/run_path2_m6_tost.py

# C3 — attention scaling by N
python scripts/run_path2_c3_attention_scaling.py --ns 3,5,10,20 --seeds 42,7,123,11,22

# C4 — settlement sensitivity and hybrid vs price-only
python scripts/run_path2_c4_settlement.py

# Optional: full training entry / ablations
python scripts/run_experiment.py --episodes 200
python scripts/run_ablations.py --quick
```

Final JSON outputs used in the manuscript tables are under `results/path2/` (wholesale / logged primaries only). Exact numeric claims in the paper take precedence if a file and the text ever disagree.

## 7. Model weights

Trained model weights are not included in this repository.

Weights will be available on request to the corresponding author on a reasonable request.

Figure-generation scripts and manuscript plot assets are likewise not included; they are available on the same basis. See `ARTIFACTS.md`.

## 8. License and data

Code in this folder is released to support reproduction of the submitted paper (MIT License; see `LICENSE`).

AEMO market data remain under AEMO’s terms of use. Cite AEMO when using the price series. CityLearn, if used, remains under its upstream license.

## 9. Citation

Available soon (Submitted to IET Smart Grid).
