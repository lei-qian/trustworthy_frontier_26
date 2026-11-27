"""Common sample-count control. The HMC reference has 4000 draws, while the deep ensemble
has 20 members and the other surrogates draw 50 samples. To check that the dispersion,
W1 and rank-correlation differences are not a Monte Carlo sample-count effect, the cached
reference is repeatedly subsampled to K in {20, 50} draws (matching each method) and the
same fidelity metrics are recomputed against these matched-size references; the mean and
range over 30 subsamples are reported. Post-hoc analysis of the cached draws written by
make_artifacts.py; no new HMC or training.

Writes results/samplesize_control.csv.

Usage:  python scripts/run_samplesize_control.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import uq_lib as L

ART, RES = ROOT / "artifacts", ROOT / "results"
CFG = {"diabetes130": ("ref_bnn.npz", "approx_diabetes130.npz"),
       "support2": ("ref_bnn_support2.npz", "approx_support2.npz")}
METHODS_K = {"map": None, "ensemble": 20, "mc_dropout": 50, "mfvi": 50,
             "laplace": 50, "swag": 50, "evidential": 50}
N_REPEATS = 30


def main():
    rows = []
    rng = np.random.default_rng(0)
    for ds, (reffile, approxfile) in CFG.items():
        ref = np.load(ART / reffile)
        approx = np.load(ART / approxfile)
        Rfull = ref["prob_test"]                      # (4000, N)
        for m, K in METHODS_K.items():
            if K is None:
                continue
            P = approx[f"{m}__test"]                  # (K, N): the method's own samples
            full = L.fidelity(P, Rfull)               # against the full 4000-draw reference
            sub_metrics = []
            for _ in range(N_REPEATS):
                idx = rng.choice(Rfull.shape[0], size=K, replace=False)
                Rsub = Rfull[idx]                     # subsampled reference, same K as method
                sub_metrics.append(L.fidelity(P, Rsub))
            w1 = np.array([s["w1"] for s in sub_metrics])
            ratio = np.array([s["epi_ratio"] for s in sub_metrics])
            rho = np.array([s["epi_spearman"] for s in sub_metrics])
            cov = np.array([s["ref_mean_coverage"] for s in sub_metrics])
            rows.append(dict(
                dataset=ds, method=m, K=K,
                w1_full=full["w1"], w1_sub_mean=w1.mean(), w1_sub_lo=w1.min(), w1_sub_hi=w1.max(),
                ratio_full=full["epi_ratio"], ratio_sub_mean=ratio.mean(),
                ratio_sub_lo=ratio.min(), ratio_sub_hi=ratio.max(),
                rho_full=full["epi_spearman"], rho_sub_mean=np.nanmean(rho),
                rho_sub_lo=np.nanmin(rho), rho_sub_hi=np.nanmax(rho),
                cov_full=full["ref_mean_coverage"], cov_sub_mean=np.nanmean(cov),
            ))
        pd.DataFrame(rows).to_csv(RES / "samplesize_control.csv", index=False)
        print(f"{ds} done", flush=True)
    print("SAMPLESIZE CONTROL DONE", flush=True)


if __name__ == "__main__":
    main()
