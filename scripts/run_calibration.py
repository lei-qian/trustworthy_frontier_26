"""Event-risk calibration. Confidence ECE is not the same as risk calibration, so for
each method we also fit the calibration intercept and slope of the predicted mean risk
against the binary outcome (logistic regression of y on logit(p_hat)), and the
integrated calibration index (ICI): the mean absolute gap between p_hat and its
isotonic-regression calibration curve. Uses the same five-seed surrogate fits as the
rest of the audit; no HMC is needed.

Writes results/calibration.csv (Diabetes-130, SUPPORT2, ACS).

Usage:  python scripts/run_calibration.py
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import uq_lib as L

RES = ROOT / "results"
SPECS = {"diabetes130": dict(sizes=(3000, 1000, 2000, 2000)),
         "support2": dict(sizes=(2500, 800, 1500, 1500))}
METHODS = ["map", "ensemble", "mc_dropout", "mfvi", "laplace", "swag", "evidential"]
EPS = 1e-7


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))


def cox_calibration(p, y):
    z = _logit(p).reshape(-1, 1)
    lr = LogisticRegression(penalty=None, max_iter=2000).fit(z, y)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def ici(p, y):
    iso = IsotonicRegression(out_of_bounds="clip").fit(p, y)
    p_smooth = iso.predict(p)
    return float(np.mean(np.abs(p - p_smooth)))


def main(n_seeds=5):
    rows = []
    for name, spec in SPECS.items():
        t0 = time.time()
        sp = L.make_splits(L.LOADERS[name](), sizes=spec["sizes"])
        for seed in range(n_seeds):
            ap = L.fit_approximations(sp, seed=seed, splits=("test", "shift"))
            for m in METHODS:
                for split in ("test", "shift"):
                    p = ap[m][split].mean(0); y = sp[f"y_{split}"]
                    a, b = cox_calibration(p, y)
                    rows.append(dict(dataset=name, seed=seed, method=m, split=split,
                                     cal_intercept=a, cal_slope=b, ici=ici(p, y)))
        pd.DataFrame(rows).to_csv(RES / "calibration.csv", index=False)
        print(f"{name} calibration done ({time.time()-t0:.0f}s)", flush=True)

    t0 = time.time()
    sp = L.make_splits_domain(L.load_acs_pubcov(), sizes=(3000, 1000, 2000, 2000))
    for seed in range(n_seeds):
        ap = L.fit_approximations(sp, seed=seed, splits=("test", "shift"))
        for m in METHODS:
            for split in ("test", "shift"):
                p = ap[m][split].mean(0); y = sp[f"y_{split}"]
                a, b = cox_calibration(p, y)
                rows.append(dict(dataset="acs", seed=seed, method=m, split=split,
                                 cal_intercept=a, cal_slope=b, ici=ici(p, y)))
    pd.DataFrame(rows).to_csv(RES / "calibration.csv", index=False)
    print(f"acs calibration done ({time.time()-t0:.0f}s)", flush=True)
    print("CALIBRATION DONE", flush=True)


if __name__ == "__main__":
    main()
