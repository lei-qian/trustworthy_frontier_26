"""Cache single-seed predictive draws for Diabetes-130 and SUPPORT2.

For each dataset: the HMC reference draws and the seed-0 surrogate draws on the test,
calibration and shift splits, plus the labels and subgroups. run_deferral.py,
run_samplesize_control.py, run_hpsens.py and notebooks 09-15 read these files.
The Occupancy Detection equivalents are written by run_occupancy.py.

Writes (artifacts/):
  ref_bnn.npz, approx_diabetes130.npz, diabetes130_splits.npz
  ref_bnn_support2.npz, approx_support2.npz, support2_splits.npz

Usage:  python scripts/make_artifacts.py
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import uq_lib as L

ART = ROOT / "artifacts"
CFG = {"diabetes130": ("approx_diabetes130.npz", "ref_bnn.npz", "diabetes130_splits.npz",
                       (3000, 1000, 2000, 2000)),
       "support2": ("approx_support2.npz", "ref_bnn_support2.npz", "support2_splits.npz",
                    (2500, 800, 1500, 1500))}


def main():
    ART.mkdir(exist_ok=True)
    for name, (af, rf, sf, sizes) in CFG.items():
        sp = L.make_splits(L.LOADERS[name](), sizes=sizes)
        ref = L.bnn_reference(sp, draws=1000, tune=1000, splits=("test", "cal", "shift"))
        ap = L.fit_approximations(sp, seed=0, splits=("test", "cal", "shift"))
        np.savez(ART / rf, prob_test=ref["prob_test"], prob_cal=ref["prob_cal"],
                 prob_shift=ref["prob_shift"])
        ad = {f"{m}__{s}": ap[m][s] for m in ap for s in ("test", "cal", "shift")}
        np.savez(ART / af, **ad)
        np.savez(ART / sf, y_test=sp["y_test"], y_cal=sp["y_cal"], y_shift=sp["y_shift"],
                 race_test=sp["race_test"], race_shift=sp["race_shift"])
        print(f"{name} artifacts written (ref_rhat={ref['fn_rhat_max']:.3f})", flush=True)


if __name__ == "__main__":      # required: PyMC spawns chain workers on Windows
    main()
