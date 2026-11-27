# Can On-Device Uncertainty Be Trusted? Code, results and data

Companion material for *Can On-Device Uncertainty Be Trusted? A Reference-Posterior Audit of
Scalable Uncertainty Quantification for Energy-Constrained Edge Inference*.

On four tabular tasks, full-batch NUTS (HMC) gives a near-exact **reference posterior** for a
shallow Bayesian neural network. We audit how faithfully seven scalable uncertainty methods
(MAP, deep ensemble, MC-dropout, mean-field VI, last-layer Laplace, SWAG and evidential deep
learning) recover that reference. We then ask whether the gaps matter downstream (calibration,
escalation/deferral, subgroups, shifted cohorts) and what each method costs on an embedded
device (NVIDIA Jetson Orin Nano).

## Contents

| path | what it is |
|---|---|
| `notebooks/` | the analysis notebooks, saved **with their outputs**, so they can be read without running anything |
| `notebooks/jetson_runs/` | the executed on-device runs of notebook 14 (15 W and MAXN_SUPER power modes) |
| `notebooks/jetson_diag.py`, `notebooks/run_jetson_bench.sh` | CPU-threading diagnostic and the run script used on the Jetson |
| `src/uq_lib.py` | shared pipeline: data loading, HMC reference, the seven surrogates, metrics |
| `scripts/` | experiment scripts behind the result files not written by a notebook, the table printer and the rerun check (see *Scripts* below) |
| `config.py` | seeds, paths and dataset/method lists, imported by notebooks 09–15 |
| `results/` | every result CSV behind the tables and figures of the paper |
| `results/edge/` | Jetson latency, energy and summary CSVs, and the threading diagnostic (`jetson_diag.json`) |
| `results_rerun/compare_summary.csv` | a from-scratch rerun of the figure inputs compared with `results/` |
| `data/` | copies of the raw datasets (see *Data* below) |

## Notebooks

| notebook | purpose |
|---|---|
| `00_data_diabetes130` | Diabetes-130 early-readmission task: splits, subgroups, elderly shift cohort |
| `01_reference_posterior` | NUTS reference for Bayesian logistic regression, with convergence checks |
| `01b_bnn_reference` | NUTS reference for the Bayesian neural network, with a function-space convergence gate |
| `02_approximations` | the seven scalable surrogates on the matched architecture |
| `03_fidelity_eval` | fidelity to the reference: predictive divergence, epistemic rank and magnitude, coverage |
| `04_trust_eval` | calibration, selective prediction, shift degradation, per-subgroup gaps |
| `05_figures` | exploratory Diabetes-130 figures |
| `06_ablations` | robustness of the fidelity ordering to width, `N` and prior scale |
| `07_multidataset` | cross-dataset replication with multi-seed 95% CIs |
| `08_frontiers_figures` | every figure of the paper, drawn from `results/` |
| `09_outcome_uq_eval` | proper scoring rules and outcome-based evaluation of the audited uncertainty |
| `10_hparam_sensitivity` | are the gaps due to the methods or to their hyperparameters? |
| `11_cost_quality_curves` | cost–quality curves and matched inference budgets |
| `12_tabular_baselines` | standard tabular baselines and tree-based uncertainty |
| `13_architecture_ablation` | do the findings survive a change of architecture or prior? |
| `14_jetson_benchmark` | on-device latency and energy on the Jetson Orin Nano |
| `15_quantization_pruning` | does quantization or pruning preserve the uncertainty signal? |

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

PyMC needs NumPy 2. Use a fresh environment rather than an existing Anaconda base.

## Scripts

Run from the repository root, e.g. `python scripts/run_core.py`. `scripts/run_all.py`
runs every stage below in dependency order; pass stage names to run a subset.

| script | writes (in `results/` unless stated) |
|---|---|
| `run_core.py` | `perseed_full.csv`, `conformal.csv`, `subgroup.csv`; `ablation_ext.csv` with `--ablation-ext` |
| `run_acs.py` | `perseed_acs.csv` |
| `run_occupancy.py` | `occupancy.csv`, `occupancy_diag.csv`, Occupancy draws in `artifacts/` |
| `run_diagnostics.py` | `rerun_diag.csv`, `rerun_lrcheck.csv` (HMC diagnostics, logistic-regression reference check) |
| `make_artifacts.py` | Diabetes-130 and SUPPORT2 draws in `artifacts/` |
| `run_deferral.py` | `deferral.csv` (reads `artifacts/`) |
| `run_controls.py` | `hmc_diag.csv`, `posthoc_calib.csv`, `ensemble_variants.csv`, `runtime.csv`, `scatter_diab.npz`, `sexshift.csv` |
| `run_experiments.py` | `ablation.csv`, `multidataset.csv` |
| `run_width.py` | `width_ext.csv` |
| `run_calibration.py` | `calibration.csv` |
| `run_noise_floor.py` | `noise_floor.csv` |
| `run_repeated_splits.py` | `repeated_splits.csv` |
| `run_samplesize_control.py` | `samplesize_control.csv` (reads `artifacts/`) |
| `run_hpsens.py` | `hpsens.csv`; `hmc_scaling.csv` with `--scaling` (reads `artifacts/`) |
| `rerun_figure_inputs.py` | a from-scratch rerun of every figure input, into `results_rerun/` and `artifacts_rerun/` |
| `compare_rerun.py` | `results_rerun/compare_summary.csv` (rerun against `results/`) |
| `make_tables.py` | prints the numbers behind the main tables from `results/` |

The other CSVs in `results/` are written by notebooks 03–15.

## Re-running

The notebooks are stored executed, so every number and figure can be checked against
`results/` without running anything.

To re-run from scratch:

1. Write the cached draws: `python scripts/make_artifacts.py` (Diabetes-130 and SUPPORT2)
   and `python scripts/run_occupancy.py` (Occupancy Detection). Notebooks 09–15, the
   escalation analysis and several scripts read these files from `artifacts/`
   (`config.DATASETS` lists them). The NUTS runs take several hours on a desktop CPU.
2. Run the scripts above (or `python scripts/run_all.py`) and notebooks `09`–`15`.
   Notebook 11 exports the seed-0 surrogates to `artifacts/edge/`, which notebooks 14
   and 15 use. Notebook `08` draws every figure of the paper from `results/`.
3. Notebook 14 runs on the Jetson. Copy `config.py`, `notebooks/` and `artifacts/edge/` to the
   device and run `notebooks/run_jetson_bench.sh`.

Notebooks `00`–`07` are the exploratory Diabetes-130 pipeline. Notebooks `00`–`02` write
files with the same names in `artifacts/`; run `scripts/make_artifacts.py` after them to
restore the versions the results were computed from.

The cached draws are about 650 MB, so they are not included in this package.

Seeds are fixed in `config.py` and in the scripts (`SEED = 20260627`, surrogate seeds 0–4).

## Data

All four datasets are public. Copies are in `data/` so the notebooks run offline.

| dataset | source | task |
|---|---|---|
| Diabetes 130-US Hospitals | UCI Machine Learning Repository (Strack et al., 2014) | 30-day readmission |
| SUPPORT2 | UCI Machine Learning Repository (Knaus et al., 1995) | in-hospital mortality |
| Occupancy Detection | UCI Machine Learning Repository (Candanedo & Feldheim, 2016) | room occupancy from ambient sensors |
| ACS Public Coverage (2018) | US Census Bureau via `folktables` (Ding et al., 2021) | public health coverage |

Please cite the original sources when using the data, and follow their licences.
