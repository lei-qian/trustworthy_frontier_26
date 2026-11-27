"""Wider networks: hidden width 64 and 128 on Diabetes-130, extending the {8, 16, 32}
width arm of run_experiments.py (same split, seed and HMC settings).

Writes results/width_ext.csv.

Usage:  python scripts/run_width.py
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import uq_lib as L
import run_experiments as R

RES = ROOT / "results"


def main():
    sp = L.make_splits(L.load_diabetes130(), sizes=(5000, 1000, 2000, 2000))
    rows = []
    for H in [64, 128]:
        sp["n_bnn"] = 2000
        ref = L.bnn_reference(sp, H=H, prior_sd=1.0, draws=1000, tune=1000)
        ap = L.fit_approximations(sp, H=H, prior_sd=1.0, seed=0)
        rows += R.eval_config(sp, ref, ap, dict(axis="width", value=H, H=H, N=2000,
                              prior_sd=1.0, fn_rhat_max=ref["fn_rhat_max"]))
        pd.DataFrame(rows).to_csv(RES / "width_ext.csv", index=False)
        print(f"width {H}: fn_rhat={ref['fn_rhat_max']:.3f}", flush=True)
    print("WIDTH DONE", flush=True)


if __name__ == "__main__":      # required: PyMC spawns chain workers on Windows
    main()
