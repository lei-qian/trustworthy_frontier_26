"""HMC reference diagnostics and the logistic-regression reference-quality check.

For Diabetes-130, SUPPORT2 and ACS: rank-normalized function-space R-hat and ESS,
divergences, BFMI, draw-count sensitivity, and the drift of the predictive mean between
two independent reference runs (seeds 20260627 and 20260628). For the two clinical
datasets it also runs L.lr_reference_check, which compares a default-length and a long
NUTS run on Bayesian logistic regression.

Writes: results/rerun_diag.csv, results/rerun_lrcheck.csv

Usage:  python scripts/run_diagnostics.py
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import uq_lib as L

RES = ROOT / "results"
CFG = [("diabetes130", (3000, 1000, 2000, 2000), False),
       ("support2", (2500, 800, 1500, 1500), False),
       ("acs", (3000, 1000, 2000, 2000), True)]


def main():
    diag, lrc = [], []
    for name, sizes, is_acs in CFG:
        t0 = time.time()
        if is_acs:
            sp = L.make_splits_domain(L.load_acs_pubcov(), sizes=sizes)
            r1 = L.bnn_reference(sp, draws=1000, tune=1500)
            r2 = L.bnn_reference(sp, draws=1000, tune=1500, seed=20260628)
        else:
            sp = L.make_splits(L.LOADERS[name](), sizes=sizes)
            r1 = L.bnn_reference(sp, draws=1000, tune=1000)
            r2 = L.bnn_reference(sp, draws=1000, tune=1000, seed=20260628)
        drift = float(np.max(np.abs(r1["test_mean"] - r2["test_mean"])))
        diag.append(dict(dataset=name, rhat_max=r1["fn_rhat_max"], rhat_med=r1["fn_rhat_med"],
                         ess_min=r1["fn_ess_min"], ess_med=r1["fn_ess_med"],
                         divergences=r1["divergences"], bfmi_min=r1["bfmi_min"],
                         bfmi_max=r1["bfmi_max"], draw_sens_250=r1["draw_sens_250"],
                         draw_sens_500=r1["draw_sens_500"], repeat_seed_drift=drift))
        pd.DataFrame(diag).to_csv(RES / "rerun_diag.csv", index=False)
        if not is_acs:
            lrc.append(dict(dataset=name, **L.lr_reference_check(sp)))
            pd.DataFrame(lrc).to_csv(RES / "rerun_lrcheck.csv", index=False)
        print(f"diagnostics {name} done ({time.time()-t0:.0f}s)", flush=True)
    print("DIAGNOSTICS DONE", flush=True)


if __name__ == "__main__":      # required: PyMC spawns chain workers on Windows
    main()
