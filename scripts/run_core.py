"""Core audit on Diabetes-130 and SUPPORT2: HMC reference, seven surrogates, five seeds.

Outputs (results/):
  perseed_full.csv  - per seed, method and split: fidelity to the reference and downstream
                      metrics, for the seven methods plus temperature-scaled MAP (map_ts)
  conformal.csv     - split-conformal (LAC) control: marginal label coverage and set size
  subgroup.csv      - bootstrapped worst-group ECE with 95% intervals and subgroup sizes
  ablation_ext.csv  - extended prior scale {0.25, 4} and N = 8000 configurations
                      (only with --ablation-ext; slow)

Usage:  python scripts/run_core.py [--ablation-ext]
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import uq_lib as L

RES = ROOT / "results"
METHODS = ["map", "ensemble", "mc_dropout", "mfvi", "laplace", "swag", "evidential"]
SPLITS = ["test", "shift"]
SPECS = {"diabetes130": dict(sizes=(3000, 1000, 2000, 2000)),
         "support2": dict(sizes=(2500, 800, 1500, 1500))}
EPS = 1e-7


def _logit(p): p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))
def _sig(z): return 1.0 / (1.0 + np.exp(-z))


def fit_temperature(logit_cal, y_cal):
    from scipy.optimize import minimize_scalar
    def nll(T):
        p = np.clip(_sig(logit_cal / T), EPS, 1 - EPS)
        return -np.mean(y_cal * np.log(p) + (1 - y_cal) * np.log(1 - p))
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def conformal_lac(p_cal, y_cal, p_eval, y_eval, alpha=0.1):
    """Split-conformal (LAC) for binary labels: marginal coverage + mean set size."""
    s_cal = 1 - np.where(y_cal == 1, p_cal, 1 - p_cal)          # nonconformity of true class
    n = len(s_cal)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    qhat = np.quantile(s_cal, level, method="higher")
    inc1 = (1 - p_eval) <= qhat                                 # include label 1
    inc0 = p_eval <= qhat                                       # include label 0 (score=1-(1-p)=p)
    covered = np.where(y_eval == 1, inc1, inc0)
    return float(covered.mean()), float((inc0.astype(int) + inc1.astype(int)).mean())


def subgroup_boot(p, y, groups, B=1000, min_n=30, seed=0):
    rng = np.random.default_rng(seed)
    def worst(idx):
        eces = []
        for g in np.unique(groups[idx]):
            m = idx[groups[idx] == g]
            if len(m) >= min_n:
                eces.append(L._ece(p[m], y[m]))
        return max(eces) if eces else np.nan
    base = worst(np.arange(len(y)))
    bs = np.array([worst(rng.integers(0, len(y), len(y))) for _ in range(B)])
    bs = bs[~np.isnan(bs)]
    sizes = {str(g): int((groups == g).sum()) for g in np.unique(groups)}
    return base, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), sizes


def per_dataset(name, n_seeds=5):
    rows_f, rows_c, rows_s = [], [], []
    sp = L.make_splits(L.LOADERS[name](), sizes=SPECS[name]["sizes"])
    ref = L.bnn_reference(sp, draws=1000, tune=1000)
    # the reference's own downstream metrics (the ceiling)
    for split in SPLITS:
        t = L.trust(ref[f"prob_{split}"].mean(0), sp[f"y_{split}"], sp[f"race_{split}"])
        rows_f.append(dict(dataset=name, seed=-1, method="REFERENCE", split=split,
                           epi_ratio=1.0, w1=0.0, ref_mean_coverage=np.nan,
                           epi_spearman=1.0, mae_mean=0.0, **{k: t[k] for k in
                           ["acc", "auroc", "nll", "brier", "ece", "aurc",
                            "subgroup_ece_gap", "worst_group_ece"]}))
    for seed in range(n_seeds):
        ap = L.fit_approximations(sp, seed=seed, splits=("test", "cal", "shift"))
        # temperature-scaled MAP: control for whether a single temperature explains the gaps
        T = fit_temperature(_logit(ap["map"]["cal"][0]), sp["y_cal"])
        ap["map_ts"] = {s: _sig(_logit(ap["map"][s][0]) / T)[None] for s in ("test", "cal", "shift")}
        for m in METHODS + ["map_ts"]:
            for split in SPLITS:
                P = ap[m][split]
                f = L.fidelity(P, ref[f"prob_{split}"])
                t = L.trust(P.mean(0), sp[f"y_{split}"], sp[f"race_{split}"])
                rows_f.append(dict(dataset=name, seed=seed, method=m, split=split,
                                   **f, **{k: t[k] for k in ["acc", "auroc", "nll", "brier",
                                   "ece", "aurc", "subgroup_ece_gap", "worst_group_ece"]}))
        if seed == 0:
            # conformal control on MAP predictive probabilities
            for split in SPLITS:
                cov, sz = conformal_lac(ap["map"]["cal"][0], sp["y_cal"],
                                        ap["map"][split][0], sp[f"y_{split}"], alpha=0.1)
                rows_c.append(dict(dataset=name, split=split, target=0.90,
                                   coverage=cov, set_size=sz))
            # bootstrapped worst-group ECE for a subset of methods
            for m in ["map", "laplace", "ensemble", "mc_dropout", "mfvi"]:
                for split in SPLITS:
                    base, lo, hi, sizes = subgroup_boot(
                        ap[m][split].mean(0), sp[f"y_{split}"], sp[f"race_{split}"])
                    rows_s.append(dict(dataset=name, method=m, split=split,
                                       worst_group_ece=base, ci_lo=lo, ci_hi=hi,
                                       min_group_n=min(sizes.values()), groups=str(sizes)))
    return rows_f, rows_c, rows_s


def ablation_ext():
    rows = []
    ds = L.load_diabetes130()
    sp = L.make_splits(ds, sizes=(9000, 1000, 2000, 2000))   # large train pool for N=8000 arm
    grid = ([("prior_sd", p, dict(H=16, N=2000, prior_sd=p)) for p in (0.25, 4.0)]
            + [("n_train", 8000, dict(H=16, N=8000, prior_sd=1.0))])
    for axis, val, cfg in grid:
        t0 = time.time(); sp["n_bnn"] = cfg["N"]
        ref = L.bnn_reference(sp, H=cfg["H"], prior_sd=cfg["prior_sd"], draws=1000, tune=1000)
        ap = L.fit_approximations(sp, H=cfg["H"], prior_sd=cfg["prior_sd"], seed=0)
        for split in SPLITS:
            for m in METHODS:
                f = L.fidelity(ap[m][split], ref[f"prob_{split}"])
                t = L.trust(ap[m][split].mean(0), sp[f"y_{split}"], sp[f"race_{split}"])
                rows.append(dict(axis=axis, value=val, H=cfg["H"], N=cfg["N"],
                                 prior_sd=cfg["prior_sd"], method=m, split=split,
                                 fn_rhat_max=ref["fn_rhat_max"], epi_ratio=f["epi_ratio"],
                                 ref_mean_coverage=f["ref_mean_coverage"], w1=f["w1"],
                                 ece=t["ece"]))
        print(f"  ablation {axis}={val}: rhat={ref['fn_rhat_max']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(RES / "ablation_ext.csv", index=False)


def main():
    RES.mkdir(exist_ok=True)
    allf, allc, alls = [], [], []
    for name in SPECS:
        t0 = time.time()
        f, c, s = per_dataset(name)
        allf += f; allc += c; alls += s
        pd.DataFrame(allf).to_csv(RES / "perseed_full.csv", index=False)
        pd.DataFrame(allc).to_csv(RES / "conformal.csv", index=False)
        pd.DataFrame(alls).to_csv(RES / "subgroup.csv", index=False)
        print(f"{name} done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":      # required: PyMC spawns chain workers on Windows
    main()
    if "--ablation-ext" in sys.argv[1:]:
        ablation_ext()
    print("CORE DONE", flush=True)
