"""Control experiments on Diabetes-130 and SUPPORT2.

Outputs (results/):
  hmc_diag.csv          - predictive ESS, divergences, BFMI, draw-count sensitivity,
                          repeat-seed stability of the reference (diagnostics)
  posthoc_calib.csv     - per-method ECE / W1 / coverage / AURC before and after post-hoc
                          temperature scaling (posthoc)
  ensemble_variants.csv - canonical vs bootstrapped deep-ensemble fidelity (posthoc)
  runtime.csv           - per-method wall-clock fit + predict cost (posthoc)
  scatter_diab.npz      - per-case epistemic variance, ensemble vs HMC reference,
                          Diabetes-130 test split (posthoc)
  sexshift.csv          - fidelity and downstream metrics under a sex-based shift
                          (train on the majority sex, evaluate on the minority sex) (sexshift)

Usage:  python scripts/run_controls.py [diagnostics] [posthoc] [sexshift]   (default: all)
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import uq_lib as L
from run_core import fit_temperature, _logit, _sig

RES = ROOT / "results"
SPECS = {"diabetes130": dict(sizes=(3000, 1000, 2000, 2000)),
         "support2": dict(sizes=(2500, 800, 1500, 1500))}
METHODS = ["map", "ensemble", "mc_dropout", "mfvi", "laplace", "swag", "evidential"]


# ---------- reference with full diagnostics ----------
def ref_diag(sp, H=16, prior_sd=1.0, draws=1000, tune=1000, seed=20260627):
    Xtr = sp["X_train"][:sp["n_bnn"]].astype("float64")
    ytr = sp["y_train"][:sp["n_bnn"]].astype("float64"); F = Xtr.shape[1]
    with pm.Model():
        W1 = pm.Normal("W1", 0, prior_sd, shape=(F, H)); b1 = pm.Normal("b1", 0, prior_sd, shape=H)
        W2 = pm.Normal("W2", 0, prior_sd, shape=H); b2 = pm.Normal("b2", 0, prior_sd)
        pm.Bernoulli("y", logit_p=pm.math.dot(pm.math.tanh(pm.math.dot(Xtr, W1) + b1), W2) + b2,
                     observed=ytr)
        idata = pm.sample(draws=draws, tune=tune, chains=4, target_accept=0.9,
                          init="adapt_diag", random_seed=seed, progressbar=False)
    po = idata.posterior
    W1s, b1s, W2s, b2s = po["W1"].values, po["b1"].values, po["W2"].values, po["b2"].values

    def predict_full(Xe):                                  # [chain, draw, N]
        h = np.tanh(np.einsum("nf,cdfh->cdnh", Xe, W1s) + b1s[:, :, None, :])
        return 1.0 / (1.0 + np.exp(-(np.einsum("cdnh,cdh->cdn", h, W2s) + b2s[:, :, None])))
    return idata, predict_full


def diagnostics():
    rows = []
    for name, sc in SPECS.items():
        sp = L.make_splits(L.LOADERS[name](), sizes=sc["sizes"])
        idata, predict = ref_diag(sp, seed=20260627)
        Xt = sp["X_test"].astype("float64")
        sub = np.linspace(0, Xt.shape[0] - 1, 200).astype(int)
        P = predict(Xt[sub])                               # [C,D,200]
        da = xr.DataArray(P, dims=["chain", "draw", "point"])
        ess = az.ess(da).values
        rhat = az.rhat(da).values
        div = int(idata.sample_stats["diverging"].sum())
        E = idata.sample_stats["energy"].values            # [chain, draw]
        bfmi = (np.sum(np.diff(E, axis=1) ** 2, axis=1)
                / np.sum((E - E.mean(1, keepdims=True)) ** 2, axis=1))
        # draw-count sensitivity: predictive mean/var with 250/500 draws vs full
        full_mean = P.mean((0, 1)); full_var = P.var((0, 1))
        dmean = {}; dvar = {}
        for d in (250, 500):
            m = P[:, :d].mean((0, 1)); v = P[:, :d].var((0, 1))
            dmean[d] = float(np.abs(m - full_mean).max()); dvar[d] = float(np.abs(v - full_var).max())
        # repeat-seed stability (different seed -> predictive mean drift)
        _, predict2 = ref_diag(sp, seed=12345)
        P2mean = predict2(Xt).mean((0, 1)); P1mean = predict(Xt).mean((0, 1))
        seed_drift = float(np.abs(P1mean - P2mean).max())
        rows.append(dict(dataset=name, pred_ess_min=float(ess.min()), pred_ess_med=float(np.median(ess)),
                         pred_rhat_max=float(rhat.max()), divergences=div,
                         bfmi_min=float(np.min(bfmi)), bfmi_max=float(np.max(bfmi)),
                         drawsens_mean_250=dmean[250], drawsens_mean_500=dmean[500],
                         drawsens_var_500=dvar[500], repeat_seed_mean_drift=seed_drift))
        print(f"diag {name}: ess_min={ess.min():.0f} div={div} bfmi=[{np.min(bfmi):.2f},{np.max(bfmi):.2f}] "
              f"seed_drift={seed_drift:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(RES / "hmc_diag.csv", index=False)


# ---------- post-hoc calibration control + ensemble variants + scatter + runtime ----------
def posthoc_and_variants():
    rows, erows, rt = [], [], []
    for name, sc in SPECS.items():
        sp = L.make_splits(L.LOADERS[name](), sizes=sc["sizes"])
        ref = L.bnn_reference(sp, draws=1000, tune=1000)
        # timed approximations
        timed = {}
        for m in METHODS:
            t0 = time.time()
            ap_m = L.fit_approximations(sp, seed=0, splits=("test", "cal", "shift"), methods=(m,))
            rt.append(dict(dataset=name, method=m, seconds=round(time.time() - t0, 1)))
            timed[m] = ap_m[m]
        ap = timed
        # post-hoc temperature scaling applied to the whole predictive (per-sample logits)
        for m in METHODS:
            Tcal = fit_temperature(_logit(ap[m]["cal"].mean(0)), sp["y_cal"])
            for split in ["test", "shift"]:
                P = ap[m][split]; Pc = _sig(_logit(P) / Tcal)
                fr = L.fidelity(P, ref[f"prob_{split}"]); fc = L.fidelity(Pc, ref[f"prob_{split}"])
                tr = L.trust(P.mean(0), sp[f"y_{split}"], sp[f"race_{split}"])
                tc = L.trust(Pc.mean(0), sp[f"y_{split}"], sp[f"race_{split}"])
                rows.append(dict(dataset=name, method=m, split=split, T=round(Tcal, 2),
                                 ece_raw=tr["ece"], ece_cal=tc["ece"],
                                 w1_raw=fr["w1"], w1_cal=fc["w1"],
                                 cov_raw=fr["ref_mean_coverage"], cov_cal=fc["ref_mean_coverage"],
                                 aurc_raw=tr["aurc"], aurc_cal=tc["aurc"]))
        # bootstrapped ensemble variant
        N = sp["n_bnn"]; F = sp["n_feat"]
        import torch, torch.nn as nn
        def mlp(): return nn.Sequential(nn.Linear(F, 16), nn.Tanh(), nn.Linear(16, 1))
        Xtr = torch.tensor(sp["X_train"][:N]); ytr = torch.tensor(sp["y_train"][:N], dtype=torch.float32)
        bce = nn.BCEWithLogitsLoss()
        for split in ["test", "shift"]:
            Xe = torch.tensor(sp[f"X_{split}"]); preds = []
            for k in range(20):
                idx = np.random.default_rng(k).integers(0, N, N)
                torch.manual_seed(500 + k); mk = mlp()
                opt = torch.optim.Adam(mk.parameters(), lr=0.05, weight_decay=1.0 / N)
                for _ in range(400):
                    opt.zero_grad(); bce(mk(Xtr[idx]).squeeze(-1), ytr[idx]).backward(); opt.step()
                with torch.no_grad():
                    preds.append(torch.sigmoid(mk(Xe).squeeze(-1)).numpy())
            Pb = np.stack(preds)
            fb = L.fidelity(Pb, ref[f"prob_{split}"]); fc = L.fidelity(ap["ensemble"][split], ref[f"prob_{split}"])
            erows.append(dict(dataset=name, split=split,
                              canonical_epi_ratio=fc["epi_ratio"], boot_epi_ratio=fb["epi_ratio"],
                              canonical_cov=fc["ref_mean_coverage"], boot_cov=fb["ref_mean_coverage"]))
        # scatter arrays (Diabetes-130 only)
        if name == "diabetes130":
            np.savez(RES / "scatter_diab.npz",
                     ens_var=ap["ensemble"]["test"].var(0), ref_var=ref["prob_test"].var(0))
        print(f"posthoc/variants {name} done", flush=True)
    pd.DataFrame(rows).to_csv(RES / "posthoc_calib.csv", index=False)
    pd.DataFrame(erows).to_csv(RES / "ensemble_variants.csv", index=False)
    pd.DataFrame(rt).to_csv(RES / "runtime.csv", index=False)


# ---------- sex-based shift ----------
def make_splits_sex(ds, sizes, n_bnn=2000, seed=20260627):
    """Sex-based shift (train on the majority sex, evaluate on the minority sex), with
    train-fitted imputation, encoding and scaling. A sex split is patient-disjoint
    because sex is fixed per patient."""
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    df, num, cat = ds["df"], ds["num"], ds["cat"]
    y = np.asarray(ds["y"]); g = np.asarray(df[ds["gender_col"]])
    vals, cnt = np.unique(g, return_counts=True); maj = vals[cnt.argmax()]
    idx_id = np.where(g == maj)[0]; idx_sh = np.where(g != maj)[0]
    rng.shuffle(idx_id); rng.shuffle(idx_sh)
    ntr, nca, nte, nsh = sizes
    sel = {"train": idx_id[:ntr], "cal": idx_id[ntr:ntr + nca],
           "test": idx_id[ntr + nca:ntr + nca + nte], "shift": idx_sh[:nsh]}
    train_idx = sel["train"]
    med = df.iloc[train_idx][num].astype(float).median()
    Xn = df[num].astype(float).fillna(med).reset_index(drop=True)
    Xc = L._one_hot_train(df, train_idx, cat)
    Xall = pd.concat([Xn, Xc], axis=1).to_numpy(np.float64); n_num = len(num)
    scaler = StandardScaler().fit(Xall[train_idx, :n_num])
    race = np.asarray(df[ds["race_col"]])
    def tf(idx):
        Z = Xall[idx].copy(); Z[:, :n_num] = scaler.transform(Z[:, :n_num])
        return Z.astype(np.float32)
    out = {"n_feat": Xall.shape[1], "n_bnn": n_bnn}
    for k, idx in sel.items():
        out[f"X_{k}"] = tf(idx); out[f"y_{k}"] = y[idx]; out[f"race_{k}"] = race[idx]
    return out


def sex_shift():
    rows = []
    for name, sc in SPECS.items():
        sp = make_splits_sex(L.LOADERS[name](), sizes=sc["sizes"])
        ref = L.bnn_reference(sp, draws=1000, tune=1000)
        ap = L.fit_approximations(sp, seed=0, splits=("test", "cal", "shift"))
        for m in METHODS:
            f = L.fidelity(ap[m]["shift"], ref["prob_shift"])
            t = L.trust(ap[m]["shift"].mean(0), sp["y_shift"], sp["race_shift"])
            rows.append(dict(dataset=name, method=m, shift="sex",
                             epi_ratio=f["epi_ratio"], cov=f["ref_mean_coverage"],
                             w1=f["w1"], ece=t["ece"], auroc=t["auroc"]))
        print(f"sexshift {name}: rhat={ref['fn_rhat_max']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(RES / "sexshift.csv", index=False)


STAGES = {"diagnostics": diagnostics, "posthoc": posthoc_and_variants, "sexshift": sex_shift}

if __name__ == "__main__":      # required: PyMC spawns chain workers on Windows
    for s in sys.argv[1:] or list(STAGES):
        STAGES[s]()
    print("CONTROLS DONE", flush=True)
