"""HMC-versus-HMC noise floor. Are method-to-reference distances larger than the Monte
Carlo noise between two independent HMC references of the same model? For each dataset,
draws two independent BNN references (different random seeds, same architecture, prior
and data) and computes W1, the epistemic-variance rank correlation and the variance
ratio between them, on the same scale as the method-versus-reference fidelity metrics.
ACS is included although its reference is the least stable of the four.

Writes results/noise_floor.csv.

Usage:  python scripts/run_noise_floor.py
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wasserstein_distance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import uq_lib as L

RES = ROOT / "results"
CFG = [("diabetes130", dict(sizes=(3000, 1000, 2000, 2000)), False),
       ("support2", dict(sizes=(2500, 800, 1500, 1500)), False),
       ("acs", dict(sizes=(3000, 1000, 2000, 2000)), True)]


def w1_percase(A, B):
    Aw = A[np.linspace(0, A.shape[0] - 1, 400).astype(int)]
    Bw = B[np.linspace(0, B.shape[0] - 1, 400).astype(int)]
    return float(np.mean([wasserstein_distance(Aw[:, i], Bw[:, i]) for i in range(A.shape[1])]))


def main():
    rows = []
    for name, spec, is_acs in CFG:
        t0 = time.time()
        if is_acs:
            sp = L.make_splits_domain(L.load_acs_pubcov(), sizes=spec["sizes"])
            r1 = L.bnn_reference(sp, draws=1000, tune=1500, seed=11111)
            r2 = L.bnn_reference(sp, draws=1000, tune=1500, seed=22222)
        else:
            sp = L.make_splits(L.LOADERS[name](), sizes=spec["sizes"])
            r1 = L.bnn_reference(sp, draws=1000, tune=1000, seed=11111)
            r2 = L.bnn_reference(sp, draws=1000, tune=1000, seed=22222)
        for split in ("test", "shift"):
            A, B = r1[f"prob_{split}"], r2[f"prob_{split}"]
            w1 = w1_percase(A, B)
            varA, varB = A.var(0), B.var(0)
            rho = float(spearmanr(varA, varB).statistic)
            ratio = float(varA.mean() / varB.mean())
            rows.append(dict(dataset=name, split=split, hmc_vs_hmc_w1=w1,
                             hmc_vs_hmc_epi_rho=rho, hmc_vs_hmc_epi_ratio=ratio,
                             rhat1=r1["fn_rhat_max"], rhat2=r2["fn_rhat_max"]))
        pd.DataFrame(rows).to_csv(RES / "noise_floor.csv", index=False)
        print(f"{name} noise floor done ({time.time()-t0:.0f}s): "
              f"rhat1={r1['fn_rhat_max']:.3f} rhat2={r2['fn_rhat_max']:.3f}", flush=True)
    print("NOISE FLOOR DONE", flush=True)


if __name__ == "__main__":      # required: PyMC spawns chain workers on Windows
    main()
