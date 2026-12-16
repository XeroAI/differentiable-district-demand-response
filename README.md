# Decentralised Residential Demand Response Using a Differentiable District Model and a Linear-Programming Cost Bound

Code, data, trained controllers and result files for the paper of the same title, submitted to IET Smart Grid.

**Authors:** Saud Yonbawi, Adil Afzal, Fatima Aslam, Muhammad Rizwan, Lucia Vilčekova, Iryna Ivanochko  
**Contact:** Adil Afzal (adil@xeroai.com)

## What the paper does

A residential district of households with PV, a battery and deferrable load is operated under hybrid
price-incentive demand response. An aggregator broadcasts two signals; each household decides from its own
measurements and these signals. All policies are trained together by back-propagating the daily system cost
through a differentiable model of the district. Because the district model has consistent energy accounting,
a perfect-foresight linear programme (LP) gives a lower bound on the cost of any controller on the same day,
so every result is reported as the share of the achievable savings that a controller captures.

Main result on 30 held-out test days (share of achievable savings captured):

| Controller | Synthetic prices | Historical NSW1 prices |
|---|---|---|
| Proposed (ten seeds, mean ± s.d.) | 93.9% ± 0.2 | 94.2% ± 0.3 |
| Centralised MPC, 6 h horizon | 91.5% | 87.3% |
| Centralised MPC, 12 h horizon | 94.1% | 97.6% |
| DDPG, MADDPG, attention-critic MADDPG, MAPPO | at most 63% | at most 66% |

All numbers of the paper are in `results/v2/summary.json` and the other files of `results/v2/`.

## Contents

| Path | Content |
|---|---|
| `src/hybrid_dr/env/district_env_v2.py` | District simulator (48 half-hour steps per day, batteries, load deferral with deadlines, demand charge) |
| `src/hybrid_dr/optim/district_lp.py` | Perfect-foresight LP bound and the LP used inside MPC |
| `src/hybrid_dr/learn/diff_sim.py` | Differentiable replica of the simulator (PyTorch) used for training |
| `src/hybrid_dr/learn/bound_guided.py` | Aggregator and household networks, imitation of the LP solution (warm start) |
| `src/hybrid_dr/baselines/v2_controllers.py` | Self-consumption, rule-based control, receding-horizon MPC |
| `src/hybrid_dr/algorithms/` | Model-free baselines: DDPG, MADDPG, attention-critic MADDPG, MAPPO |
| `scripts/` | One script per experiment (see below) |
| `data/` | Price series: `aemo_nsw_prices.csv` (synthetic track), `aemo_nsw1_rrp_30min.csv` (historical NSW1 track) |
| `results/v2/` | Result files of every run reported in the paper |
| `results/v2/models/` | Trained controllers (PyTorch state dictionaries, about 16 MB in total) |
| `figures/` | Result figures of the paper |

## Installation

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A GPU is not required. The proposed controller trains in roughly 20 to 30 minutes per seed on a laptop CPU.
The model-free baselines take hours per run. The results of the paper were obtained with Python 3.10,
PyTorch 2.3, NumPy 1.26, SciPy 1.15 and pandas 2.3.

## Quick checks

```bash
# The differentiable replica reproduces the cost of the simulator (relative difference about 1e-7)
python scripts/v2_phase3_finetune.py --check

# The LP bound is tight and never violated, and energy is conserved
python scripts/v2_phase0_verify_and_baselines.py --verify

# Rebuild the summary of all results from the stored result files
python scripts/v2_make_tables.py
```

## Scripts and the results they produce

Script and result file names carry the number of the project stage in which they were written.

| Script | Experiment | Result files in `results/v2/` |
|---|---|---|
| `v2_phase0_verify_and_baselines.py` | Verification of the bound; self-consumption, rule-based control and MPC | `phase0_verify.json`, `phase0_baselines.json` |
| `v2_phase2_distill.py` | Imitation of the LP solution (used only as a warm start) | `phase2_*.json`, `models/distill_*.pt` |
| `v2_phase3_finetune.py` | Proposed method: cost training through the differentiable model; ablations and sensitivity runs | `phase3_*.json`, `models/finetune_*.pt` |
| `v2_phase4_marl_baselines.py` | DDPG, MADDPG, attention-critic MADDPG, MAPPO | `phase4_*.json` |
| `v2_phase5_robustness.py` | Full test period, changed districts, transfer between the price tracks (no retraining) | `phase5_full_*`, `phase5_mismatch_*`, `phase5_transfer_*` |
| `v2_phase5b_rescale.py` | Reduced battery power limit with rescaled battery action | `phase5_rescale_*.json` |
| `v2_phase5c_forecast.py` | Sensitivity to the forecast error | `phase5_forecast_*.json` |
| `v2_phase6_analysis.py` | Daily bound ratio, cost components, value of battery and deferral, learned signals | `phase6_analysis.json` |
| `v2_phase6b_households.py` | Household-level behaviour on one day | `phase6b_households.json` |
| `v2_phase7_timing.py` | Computation time per control step | `phase7_timing.json` |
| `v2_phase8_commloss.py` | Calm and volatile days, weekly stability, loss of the broadcast | `phase8_commloss.json` |
| `v2_make_tables.py` | Summary of all runs | `summary.json` |
| `v2_make_figures.py` | Comparison, example day and training-curve figures | `figures/` |

Names used in the files:

- Price tracks: `synthetic` and `real_nsw1` (historical NSW1 prices).
- `e2e_scratch`: the proposed controller, trained from random parameters. `lp_distilled`: the same training
  started from the imitation warm start. `none_scratch`: trained without the broadcast signals.
- `mpc_h6`, `mpc_h12`, `mpc_h24`: MPC horizon in half-hour steps, that is 3 h, 6 h and 12 h.
- `_N10`, `_N20`, `_dc0.15`, `_dc0.45`: number of households and demand charge of the sensitivity runs.
- `abl_*`: design variants (network width, learning rate, batch size, number of training days).
- `sigdrop_*`: controller trained with withheld broadcasts. `_dr`: controller trained on randomised districts.
- Savings capture is `(C_no_control - C) / (C_no_control - C_LP)`; the bound ratio `rho` is `C / C_LP`.

## Reproducing the results

The evaluation scripts skip an experiment when its result file exists. Delete the file to recompute it.
The days of each price track are split in time order into training, validation and test periods (70/10/20);
the reported test days are never used for training or model selection.

```bash
# Classical controllers and verification
python scripts/v2_phase0_verify_and_baselines.py --verify --baselines --days 30

# Proposed controller, seeds 0 to 9, on both tracks
python scripts/v2_phase3_finetune.py --track synthetic --variant e2e --seed 0 --updates 2000
python scripts/v2_phase3_finetune.py --track real_nsw1 --variant e2e --seed 0 --updates 2000

# Ablation without broadcast signals (seeds 0 to 2)
python scripts/v2_phase3_finetune.py --track synthetic --variant none --seed 0 --updates 2000

# Ablation with the imitation warm start (seeds 0 to 9)
python scripts/v2_phase2_distill.py --track synthetic --variant lp --seed 0 --workers 1 --iters 0
python scripts/v2_phase3_finetune.py --track synthetic --variant lp --seed 0 --updates 2000 \
    --init results/v2/models/distill_synthetic_lp_s0.pt

# Sensitivity: number of households and demand charge
python scripts/v2_phase3_finetune.py --track synthetic --variant e2e --seed 0 --updates 2000 \
    --households 10 --demand-charge 0.3 --with-classical

# Design variants, for example a wider network
python scripts/v2_phase3_finetune.py --track synthetic --variant e2e --seed 0 --updates 2000 \
    --hidden 256 --tag abl_synthetic_h256

# Controller trained with withheld broadcasts
python scripts/v2_phase3_finetune.py --track synthetic --variant e2e --seed 0 --updates 2000 \
    --sig-dropout 0.5 --tag sigdrop_synthetic

# Model-free baselines (DDPG and MADDPG: seeds 0 to 4, 3000 episodes; MAPPO: seeds 0 to 4,
# 10000 episodes; attention-critic MADDPG: seeds 0 to 2, 1000 episodes)
python scripts/v2_phase4_marl_baselines.py --track synthetic --algo maddpg --seed 0 --episodes 3000
python scripts/v2_phase4_marl_baselines.py --track synthetic --algo mappo --seed 0 --episodes 10000 --eval-every 500
python scripts/v2_phase4_marl_baselines.py --track synthetic --algo attention_maddpg --seed 0 --episodes 1000

# Evaluations of the trained controllers (no training)
python scripts/v2_phase5_robustness.py --parts full mismatch transfer
python scripts/v2_phase5b_rescale.py
python scripts/v2_phase5c_forecast.py
python scripts/v2_phase6_analysis.py
python scripts/v2_phase6b_households.py
python scripts/v2_phase7_timing.py
python scripts/v2_phase8_commloss.py

# Summary and figures
python scripts/v2_make_tables.py
python scripts/v2_make_figures.py
```

Small numerical differences between machines and library versions are possible for the trained controllers.
The stored controllers in `results/v2/models/` reproduce the evaluation results of the paper.

## Data

`data/aemo_nsw1_rrp_30min.csv` contains historical half-hourly regional reference prices of the NSW1 region
of the Australian National Electricity Market, published by the
[Australian Energy Market Operator (AEMO)](https://www.aemo.com.au/). AEMO data remain subject to AEMO's
terms of use; please cite AEMO when using the series. `data/aemo_nsw_prices.csv` is a synthetic price series.
Household load and PV profiles are generated by the simulator from the seeds given in the code.

## Licence

The code is released under the MIT License (see `LICENSE`).

## Citation

The paper is under review at IET Smart Grid. A citation entry will be added on publication.
