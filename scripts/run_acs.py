"""ACS Public Coverage (folktables) with a natural geographic shift: train in Washington,
evaluate the shift cohort in Mississippi. Same protocol as run_core.py.

Writes results/perseed_acs.csv (five seeds, fidelity and downstream metrics).

Usage:  python scripts/run_acs.py
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import uq_lib as L
from run_core import fit_temperature, _logit, _sig

RES = ROOT / "results"
METHODS = ["map", "ensemble", "mc_dropout", "mfvi", "laplace", "swag", "evidential"]
SPLITS = ["test", "shift"]


def main(n_seeds=5):
    t0 = time.time()
    sp = L.make_splits_domain(L.load_acs_pubcov(), sizes=(3000, 1000, 2000, 2000))
    ref = L.bnn_reference(sp, draws=1000, tune=1500)
    print(f"ACS reference fn_rhat_max={ref['fn_rhat_max']:.3f}", flush=True)
    rows = []
    for split in SPLITS:
        t = L.trust(ref[f"prob_{split}"].mean(0), sp[f"y_{split}"], sp[f"race_{split}"])
        rows.append(dict(dataset="acs_pubcov", seed=-1, method="REFERENCE", split=split,
                         epi_ratio=1.0, w1=0.0, ref_mean_coverage=np.nan, epi_spearman=1.0,
                         mae_mean=0.0, **{k: t[k] for k in ["acc", "auroc", "nll", "brier",
                         "ece", "aurc", "subgroup_ece_gap", "worst_group_ece"]}))
    for seed in range(n_seeds):
        ap = L.fit_approximations(sp, seed=seed, splits=("test", "cal", "shift"))
        T = fit_temperature(_logit(ap["map"]["cal"][0]), sp["y_cal"])
        ap["map_ts"] = {s: _sig(_logit(ap["map"][s][0]) / T)[None] for s in ("test", "cal", "shift")}
        for m in METHODS + ["map_ts"]:
            for split in SPLITS:
                f = L.fidelity(ap[m][split], ref[f"prob_{split}"])
                t = L.trust(ap[m][split].mean(0), sp[f"y_{split}"], sp[f"race_{split}"])
                rows.append(dict(dataset="acs_pubcov", seed=seed, method=m, split=split, **f,
                                 **{k: t[k] for k in ["acc", "auroc", "nll", "brier",
                                 "ece", "aurc", "subgroup_ece_gap", "worst_group_ece"]}))
        pd.DataFrame(rows).to_csv(RES / "perseed_acs.csv", index=False)
        print(f"  seed {seed} done", flush=True)
    print(f"ACS DONE ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":      # required: PyMC spawns chain workers on Windows
    main()
