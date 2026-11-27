"""Repeated data splits. Seed variability alone does not show robustness to which records
land in train / cal / test / shift. For SUPPORT2 and Diabetes-130, in addition to the
default split (data_split=0, seed 20260627), draw two further independent splits
(different records in every partition) and repeat the full HMC + three-seed surrogate
pipeline on each. The data_split column lets the between-split spread be compared with
the within-split (surrogate-seed) spread.

Writes results/repeated_splits.csv.

Usage:  python scripts/run_repeated_splits.py
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import uq_lib as L

RES = ROOT / "results"
SPECS = {"diabetes130": dict(sizes=(3000, 1000, 2000, 2000)),
         "support2": dict(sizes=(2500, 800, 1500, 1500))}
METHODS = ["map", "ensemble", "mc_dropout", "mfvi", "laplace", "swag", "evidential"]
SPLIT_SEEDS = [20260627, 1001, 1002]   # split 0 is the default seed
N_APPROX_SEEDS = 3


def eval_one(name, spec, split_idx, split_seed):
    t0 = time.time()
    sp = L.make_splits(L.LOADERS[name](), sizes=spec["sizes"], seed=split_seed)
    ref = L.bnn_reference(sp, draws=1000, tune=1000)
    rows = []
    for split in ("test", "shift"):
        t = L.trust(ref[f"prob_{split}"].mean(0), sp[f"y_{split}"], sp[f"race_{split}"])
        rows.append(dict(dataset=name, data_split=split_idx, seed=-1, method="REFERENCE",
                         split=split, epi_ratio=1.0, w1=0.0, ref_mean_coverage=np.nan,
                         epi_spearman=1.0, mae_mean=0.0, **{k: t[k] for k in
                         ["acc", "auroc", "ece", "aurc"]}))
    for aseed in range(N_APPROX_SEEDS):
        ap = L.fit_approximations(sp, seed=aseed, splits=("test", "shift"))
        for m in METHODS:
            for split in ("test", "shift"):
                P = ap[m][split]
                f = L.fidelity(P, ref[f"prob_{split}"])
                t = L.trust(P.mean(0), sp[f"y_{split}"], sp[f"race_{split}"])
                rows.append(dict(dataset=name, data_split=split_idx, seed=aseed, method=m,
                                 split=split, **f, **{k: t[k] for k in ["acc", "auroc", "ece", "aurc"]}))
    print(f"  {name} split={split_idx} (seed={split_seed}) done ({time.time()-t0:.0f}s), "
          f"rhat={ref['fn_rhat_max']:.3f}", flush=True)
    return rows


def main():
    all_rows = []
    for name, spec in SPECS.items():
        for i, sseed in enumerate(SPLIT_SEEDS):
            all_rows += eval_one(name, spec, i, sseed)
            pd.DataFrame(all_rows).to_csv(RES / "repeated_splits.csv", index=False)
    print("REPEATED SPLITS DONE", flush=True)


if __name__ == "__main__":      # required: PyMC spawns chain workers on Windows
    main()
