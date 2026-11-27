"""Reusable pipeline for the reference-posterior UQ audit.

The pedagogical notebooks (00-04) keep their training inline; this module powers the
batch experiments (ablations, multi-dataset, multi-seed) so that logic is written once.
All approximations target the SAME architecture + N(0, prior_sd^2) prior as the BNN
reference (matched model class), except evidential DL (deliberate exception).
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_
from scipy.stats import wasserstein_distance, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from ucimlrepo import fetch_ucirepo

DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)


# ======================= DATA =======================
def _cache(uid, name):
    p = DATA / f"{name}_raw.csv"
    if p.exists():
        return pd.read_csv(p, low_memory=False)
    d = fetch_ucirepo(id=uid)
    df = pd.concat([d.data.features, d.data.targets], axis=1)
    df.to_csv(p, index=False)
    return df


def _attach_diabetes_ids(df):
    """The cached UCI features table drops the identifier columns. Fetch patient_nbr
    (row-aligned) via ucimlrepo so encounters can be grouped by patient, and re-cache."""
    from ucimlrepo import fetch_ucirepo
    ids = fetch_ucirepo(id=296).data.ids.reset_index(drop=True)
    df = df.reset_index(drop=True)
    assert len(ids) == len(df), f"id/feature row mismatch: {len(ids)} vs {len(df)}"
    df["patient_nbr"] = ids["patient_nbr"].to_numpy()
    df.to_csv(DATA / "diabetes130_raw.csv", index=False)   # re-cache with patient_nbr
    return df


def load_diabetes130():
    """Return RAW (un-imputed, un-encoded) data; preprocessing is fit on train in
    make_splits to avoid evaluation-information leakage. patient_nbr enables a
    patient-grouped split so no patient spans train/cal/test."""
    df = _cache(296, "diabetes130")
    if "patient_nbr" not in df.columns:
        df = _attach_diabetes_ids(df)
    df["y"] = (df["readmitted"] == "<30").astype(int)
    df = df.replace("?", np.nan).drop(columns=["weight", "payer_code",
                                               "medical_specialty", "readmitted"])
    num = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
    df["age_num"] = df["age"].map({f"[{i}-{i+10})": i + 5 for i in range(0, 100, 10)})
    num += ["age_num"]
    cat = ["race", "gender", "A1Cresult", "max_glu_serum", "change", "diabetesMed", "insulin"]
    for c in cat:
        df[c] = df[c].fillna("Missing").astype(str)
    df["race"] = df["race"].where(df["race"].isin(
        {"Caucasian", "AfricanAmerican", "Hispanic"}), "Other")
    df["admission_grp"] = df["admission_type_id"].map(
        {1: "emergency", 2: "urgent", 3: "elective"}).fillna("other")
    cat += ["admission_grp"]
    df = df[df["gender"] != "Unknown/Invalid"].dropna(subset=num).reset_index(drop=True)
    return {"df": df, "num": num, "cat": cat, "race_col": "race", "gender_col": "gender",
            "age": df["age_num"].to_numpy(float), "patient": df["patient_nbr"].to_numpy(),
            "y": df["y"].to_numpy()}


def load_support2():
    """Return RAW data with numeric columns coerced but NOT imputed; median imputation
    and one-hot encoding are fit on the train split in make_splits (no leakage)."""
    df = _cache(880, "support2")
    df["y"] = df["hospdead"].astype(int)
    num = ["age", "num.co", "scoma", "sps", "aps", "meanbp", "hrt", "resp", "temp",
           "wblc", "sod", "crea", "hday"]
    cat = ["sex", "dzgroup", "dzclass", "race", "dnr", "diabetes", "dementia", "ca"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")     # keep NaN; imputed on train later
    for c in cat:
        df[c] = df[c].fillna("Missing").astype(str)
    keep = df["race"].value_counts().head(3).index        # race is a subgroup label, not a feature
    df["race"] = df["race"].where(df["race"].isin(keep), "other")
    df = df.dropna(subset=["y"]).reset_index(drop=True)
    return {"df": df, "num": num, "cat": cat, "race_col": "race", "gender_col": "sex",
            "age": df["age"].to_numpy(float), "patient": None, "y": df["y"].to_numpy()}


def _one_hot_train(df, train_idx, cat):
    """One-hot encode using ONLY categories seen in the train partition; categories
    absent from train map to the all-zeros (dropped) level, so no test-set information
    enters the encoding."""
    parts = []
    for c in cat:
        levels = sorted(df.iloc[train_idx][c].astype(str).unique())
        s = pd.Categorical(df[c].astype(str), categories=levels)
        parts.append(pd.get_dummies(s, prefix=c, drop_first=True, dtype=float).reset_index(drop=True))
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=range(len(df)))


def load_acs_pubcov(in_state="WA", ood_state="MS", year="2018"):
    """ACS Public Coverage (folktables) with a natural geographic shift: train on
    `in_state`, OOD-test on `ood_state`. The state feature ST is dropped so the domain
    is not trivially encoded. Subgroups = race (RAC1P, grouped White/Black/Other)."""
    from folktables import ACSDataSource, ACSPublicCoverage
    src = ACSDataSource(survey_year=year, horizon="1-Year", survey="person",
                        root_dir=str(DATA / "acs"))
    frames = []
    for st, dom in [(in_state, 0), (ood_state, 1)]:
        raw = src.get_data(states=[st], download=True)
        fdf, ydf, gdf = ACSPublicCoverage.df_to_pandas(raw)
        fdf = fdf.drop(columns=["ST"])                      # avoid trivial domain leakage
        d = fdf.copy()
        d["__y"] = np.asarray(ydf).ravel().astype(int)
        d["__race"] = np.asarray(gdf).ravel()
        d["__dom"] = dom
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    feat = [c for c in df.columns if not c.startswith("__")]
    rc = df["__race"].to_numpy()
    race = np.array(["White" if r == 1 else "Black" if r == 2 else "Other" for r in rc])
    return dict(X=df[feat].to_numpy().astype(np.float64), y=df["__y"].to_numpy(),
                n_num=len(feat), feat_names=feat, race=race,
                gender=df["SEX"].to_numpy(), age=df["AGEP"].to_numpy(),
                domain=df["__dom"].to_numpy())


def load_occupancy(drop_light=True, block_minutes=30, embargo_minutes=5):
    """UCI Occupancy Detection (id 357): infer room occupancy from an ambient sensor
    node (temperature, humidity, CO2, humidity ratio) in an office. Natural deployment
    shift: the three original files are distinct recording periods, and `ucimlrepo`
    returns them concatenated with the per-file header rows preserved as data, so the
    boundaries are recovered exactly (8143 / 2665 / 9752 rows).

      domain 0 = training period (2015-02-04 17:51 -> 02-10 09:33)
      domain 1 = second test period (2015-02-11 14:48 -> 02-18 09:19), a later week

    `drop_light=True` removes the Light channel. With Light the task is degenerate for
    a UQ audit (AUROC 0.99 on every period, so almost no errors remain to rank); the
    ambient-only variant is both the harder and the operationally interesting one,
    since a light channel conflates occupancy with lighting state. Ambient-only AUROC
    is ~0.95 in-domain and ~0.76 on the later week, i.e. a real, unconstructed shift.

    Consecutive minute-level readings are near-duplicates (mean |diff| 0.015 z-units),
    so rows must NOT be shuffled individually. `block` assigns contiguous
    `block_minutes` segments, and make_splits_domain keeps a whole block inside one
    partition. Subgroups = time-of-day bucket, the operating-condition analogue of the
    demographic subgroups used on the other datasets."""
    p = DATA / "occupancy_raw.csv"
    if p.exists():
        df = pd.read_csv(p, low_memory=False)
    else:
        d = fetch_ucirepo(id=357)
        df = pd.concat([d.data.features, d.data.targets], axis=1)
        df.to_csv(p, index=False)
    # the repeated per-file header rows survive the concatenation as data rows
    df = df[pd.to_numeric(df["Occupancy"], errors="coerce").notna()].reset_index(drop=True)
    # HumidityRatio is a deterministic thermodynamic function of Temperature and
    # Humidity, not an independent sensor channel: it carries no extra information
    # (AUROC unchanged) but correlates 0.93 with Humidity, raising the design-matrix
    # condition number from 2.9 to 51 and making the BNN posterior a ridge that NUTS
    # traverses very slowly. The three channels below are the node's actual sensors.
    num = ["Temperature", "Humidity", "CO2"]
    if not drop_light:
        num.insert(2, "Light")
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["y"] = pd.to_numeric(df["Occupancy"]).astype(int)
    df["dt"] = pd.to_datetime(df["date"])

    # File boundaries = the two >10-minute jumps in the concatenated timeline.
    gaps = np.where(np.abs(df["dt"].diff().dt.total_seconds().to_numpy()) > 600)[0]
    assert len(gaps) == 2, f"expected 2 file boundaries, found {len(gaps)}"
    seg = np.zeros(len(df), int)
    seg[gaps[0]:gaps[1]] = 1                                  # datatest.txt  (earlier week)
    seg[gaps[1]:] = 2                                         # datatest2.txt (later week)
    df["seg"] = seg
    df = df[df["seg"] != 1]                                   # hold out test1; see docstring
    df = df.dropna(subset=num + ["y"]).reset_index(drop=True)

    hour = df["dt"].dt.hour.to_numpy()
    period = np.select([hour < 6, hour < 12, hour < 18],
                       ["night", "morning", "afternoon"], "evening")
    epoch_s = df["dt"].astype("datetime64[s]").astype("int64").to_numpy()   # unit-safe
    block = epoch_s // (block_minutes * 60)                   # contiguous time blocks
    # Embargo: drop the tail of every block so no two retained rows in different
    # blocks are within embargo_minutes of each other. Without it, the last row of a
    # train block and the first row of an adjacent test block are one minute and
    # ~0.015 z-units apart -- a residual leak that block assignment alone misses.
    keep = (epoch_s % (block_minutes * 60)) < (block_minutes - embargo_minutes) * 60
    df, block, period, hour = df[keep], block[keep], period[keep], hour[keep]
    return dict(X=df[num].to_numpy(np.float64), y=df["y"].to_numpy(),
                n_num=len(num), feat_names=num, race=period,
                gender=period, age=hour.astype(float),
                domain=(df["seg"].to_numpy() == 2).astype(int), block=block)


LOADERS = {"diabetes130": load_diabetes130, "support2": load_support2,
           "acs_pubcov": load_acs_pubcov, "occupancy": load_occupancy}

# partition sizes (train, cal, test, shift) used for every reported result
SIZES = {"diabetes130": (3000, 1000, 2000, 2000), "support2": (2500, 800, 1500, 1500),
         "occupancy": (2500, 800, 1500, 1500), "acs_pubcov": (3000, 1000, 2000, 2000)}


def load_split(name, seed=20260627):
    """Rebuild the paper's partitions for `name` (deterministic, train-fitted preprocessing)."""
    if name in ("occupancy", "acs_pubcov"):
        return make_splits_domain(LOADERS[name](), sizes=SIZES[name], n_bnn=2000, seed=seed)
    return make_splits(LOADERS[name](), sizes=SIZES[name], seed=seed)


def make_splits_domain(ds, sizes=(3000, 1000, 2000, 2000), n_bnn=2000, seed=20260627):
    """Like make_splits but the shift cohort is a held-out domain (ds['domain']==1).

    When ds carries a 'block' key (autocorrelated time series), whole blocks are kept
    inside one partition so that near-duplicate neighbouring rows cannot span
    train/cal/test -- the same protection _grouped_id_split gives patients."""
    rng = np.random.default_rng(seed)
    X, y, n_num, dom = ds["X"], ds["y"], ds["n_num"], ds["domain"]
    idx_id = np.where(dom == 0)[0]; idx_sh = np.where(dom == 1)[0]
    ntr, nca, nte, nsh = sizes
    blk = ds.get("block")
    if blk is None:
        rng.shuffle(idx_id); rng.shuffle(idx_sh)
        sel = {"train": idx_id[:ntr], "cal": idx_id[ntr:ntr + nca],
               "test": idx_id[ntr + nca:ntr + nca + nte], "shift": idx_sh[:nsh]}
    else:
        blk = np.asarray(blk)
        sel = _grouped_id_split(blk, idx_id, sizes, rng)       # block-grouped in-domain
        by_b = {}
        for i in idx_sh:
            by_b.setdefault(blk[i], []).append(i)
        bs = np.array(list(by_b.keys())); rng.shuffle(bs)
        take = []
        for b in bs:
            if len(take) >= nsh:
                break
            take.extend(by_b[b])
        sel["shift"] = np.array(take[:nsh], dtype=int)
    scaler = StandardScaler().fit(X[sel["train"], :n_num])

    def tf(idx):
        Z = X[idx].copy(); Z[:, :n_num] = scaler.transform(Z[:, :n_num]); return Z

    out = {"n_feat": X.shape[1], "n_bnn": n_bnn}
    for k, idx in sel.items():
        out[f"X_{k}"] = tf(idx).astype(np.float32)
        out[f"y_{k}"] = y[idx]
        out[f"race_{k}"] = ds["race"][idx]
    return out


def _grouped_id_split(patient, idx_id, sizes, rng):
    """Assign whole patients to train/cal/test so no patient spans partitions."""
    ntr, nca, nte, _ = sizes
    by_pat = {}
    for i in idx_id:
        by_pat.setdefault(patient[i], []).append(i)
    pats = np.array(list(by_pat.keys())); rng.shuffle(pats)
    sel = {"train": [], "cal": [], "test": []}
    targets = {"train": ntr, "cal": nca, "test": nte}
    order = ["train", "cal", "test"]; k = 0
    for p in pats:
        while k < len(order) and len(sel[order[k]]) >= targets[order[k]]:
            k += 1
        if k >= len(order):
            break
        sel[order[k]].extend(by_pat[p])
    return {kk: np.array(vv, dtype=int) for kk, vv in sel.items()}


def make_splits(ds, sizes=(3000, 1000, 2000, 2000), n_bnn=2000, seed=20260627):
    """Split into train/cal/test (age<70) + shift (age>=70). Preprocessing (median
    imputation, one-hot encoding, standardisation) is fit on TRAIN ONLY. When patient
    ids are present the in-distribution split is patient-grouped and patients with any
    age>=70 encounter are routed entirely to the shift cohort, so no patient leaks."""
    rng = np.random.default_rng(seed)
    df, num, cat = ds["df"], ds["num"], ds["cat"]
    age = np.asarray(ds["age"], float); y = np.asarray(ds["y"]); patient = ds["patient"]
    ntr, nca, nte, nsh = sizes
    elderly = age >= 70
    if patient is not None:
        patient = np.asarray(patient)
        elderly_pat = np.unique(patient[elderly])
        idx_id = np.where(~np.isin(patient, elderly_pat))[0]   # never-elderly patients only
        idx_sh = np.where(elderly)[0]
        sel = _grouped_id_split(patient, idx_id, sizes, rng)
        rng.shuffle(idx_sh); sel["shift"] = idx_sh[:nsh]
    else:
        idx_id = np.where(~elderly)[0]; idx_sh = np.where(elderly)[0]
        rng.shuffle(idx_id); rng.shuffle(idx_sh)
        sel = {"train": idx_id[:ntr], "cal": idx_id[ntr:ntr + nca],
               "test": idx_id[ntr + nca:ntr + nca + nte], "shift": idx_sh[:nsh]}

    train_idx = sel["train"]
    med = df.iloc[train_idx][num].astype(float).median()            # train-fitted imputation
    Xn = df[num].astype(float).fillna(med).reset_index(drop=True)
    Xc = _one_hot_train(df, train_idx, cat)                          # train-fitted encoding
    Xall = pd.concat([Xn, Xc], axis=1).to_numpy(np.float64)
    n_num = len(num)
    scaler = StandardScaler().fit(Xall[train_idx, :n_num])          # train-fitted scaling
    race = np.asarray(df[ds["race_col"]])

    def tf(idx):
        Z = Xall[idx].copy(); Z[:, :n_num] = scaler.transform(Z[:, :n_num])
        return Z.astype(np.float32)

    out = {"n_feat": Xall.shape[1], "n_bnn": n_bnn}
    for k, idx in sel.items():
        out[f"X_{k}"] = tf(idx); out[f"y_{k}"] = y[idx]; out[f"race_{k}"] = race[idx]
    return out


# ======================= REFERENCE (PyMC NUTS BNN) =======================
def bnn_reference(sp, H=16, prior_sd=1.0, draws=1000, tune=1000, seed=20260627,
                  splits=("test", "cal", "shift")):
    import pymc as pm
    Xtr = sp["X_train"][:sp["n_bnn"]].astype("float64")
    ytr = sp["y_train"][:sp["n_bnn"]].astype("float64")
    F = Xtr.shape[1]
    with pm.Model() as m:
        W1 = pm.Normal("W1", 0.0, prior_sd, shape=(F, H))
        b1 = pm.Normal("b1", 0.0, prior_sd, shape=H)
        W2 = pm.Normal("W2", 0.0, prior_sd, shape=H)
        b2 = pm.Normal("b2", 0.0, prior_sd)
        logit = pm.math.dot(pm.math.tanh(pm.math.dot(Xtr, W1) + b1), W2) + b2
        pm.Bernoulli("y", logit_p=logit, observed=ytr)
        idata = pm.sample(draws=draws, tune=tune, chains=4, target_accept=0.9,
                          init="adapt_diag", random_seed=seed, progressbar=False)
    po = idata.posterior
    W1s, b1s, W2s, b2s = (po["W1"].values, po["b1"].values, po["W2"].values, po["b2"].values)
    C, D = W1s.shape[0], W1s.shape[1]

    def predict(Xe):
        h = np.tanh(np.einsum("nf,cdfh->cdnh", Xe, W1s) + b1s[:, :, None, :])
        return 1.0 / (1.0 + np.exp(-(np.einsum("cdnh,cdh->cdn", h, W2s) + b2s[:, :, None])))

    import arviz as az
    import xarray as xr
    Pt = predict(sp["X_test"].astype("float64"))                    # (chain, draw, obs)
    da = xr.DataArray(Pt, dims=("chain", "draw", "obs"))
    rh = az.rhat(da, method="rank").values                          # rank-normalized split-Rhat
    ess = az.ess(da, method="bulk").values
    try:
        ndiv = int(idata.sample_stats["diverging"].values.sum())
    except Exception:
        ndiv = -1
    try:                                                            # BFMI per chain from energy
        E = idata.sample_stats["energy"].values                    # (chain, draw)
        bf = np.array([np.sum(np.diff(E[c]) ** 2) / np.sum((E[c] - E[c].mean()) ** 2)
                       for c in range(E.shape[0])])
        bfmi_min, bfmi_max = float(bf.min()), float(bf.max())
    except Exception:
        bfmi_min, bfmi_max = float("nan"), float("nan")
    # draw sensitivity: max change in per-case predictive mean using 250/500 vs all draws
    mean_all = Pt.reshape(C * D, -1).mean(0)
    ds250 = float(np.max(np.abs(Pt[:, :250 // C + 1].reshape(-1, Pt.shape[2]).mean(0) - mean_all)))
    ds500 = float(np.max(np.abs(Pt[:, :500 // C + 1].reshape(-1, Pt.shape[2]).mean(0) - mean_all)))
    ref = {"fn_rhat_max": float(np.nanmax(rh)), "fn_rhat_med": float(np.nanmedian(rh)),
           "fn_ess_min": float(np.nanmin(ess)), "fn_ess_med": float(np.nanmedian(ess)),
           "divergences": ndiv, "bfmi_min": bfmi_min, "bfmi_max": bfmi_max,
           "draw_sens_250": ds250, "draw_sens_500": ds500,
           "test_mean": mean_all.astype("float32")}       # for repeat-seed drift comparison
    for s in splits:
        ref[f"prob_{s}"] = predict(sp[f"X_{s}"].astype("float64")).reshape(C * D, -1).astype("float32")
    return ref


def lr_reference_check(sp, prior_sd=1.0, draws=1000, tune=1000, long_mult=8, seed=20260627):
    """Reference-quality check. Bayesian logistic regression is unimodal
    and log-concave, so a long NUTS run is effectively exact. We compare the standard
    reference-length run to a `long_mult`x-longer run on the test split and report the
    largest discrepancy in per-case posterior-mean risk and in the 2.5/97.5 quantiles."""
    import pymc as pm
    Xtr = sp["X_train"][:sp["n_bnn"]].astype("float64")
    ytr = sp["y_train"][:sp["n_bnn"]].astype("float64")
    Xte = sp["X_test"].astype("float64"); F = Xtr.shape[1]

    def run(nd, nt):
        with pm.Model():
            w = pm.Normal("w", 0.0, prior_sd, shape=F)
            b = pm.Normal("b", 0.0, prior_sd)
            pm.Bernoulli("y", logit_p=pm.math.dot(Xtr, w) + b, observed=ytr)
            idata = pm.sample(draws=nd, tune=nt, chains=4, target_accept=0.9,
                              init="adapt_diag", random_seed=seed, progressbar=False)
        ws = idata.posterior["w"].values.reshape(-1, F)
        bs = idata.posterior["b"].values.reshape(-1)
        return 1.0 / (1.0 + np.exp(-(Xte @ ws.T + bs)))            # (n_obs, n_draws)

    Ps, Pl = run(draws, tune), run(draws * long_mult, tune * long_mult)
    qs, ql = np.percentile(Ps, [2.5, 97.5], axis=1), np.percentile(Pl, [2.5, 97.5], axis=1)
    return {"max_mean_diff": float(np.max(np.abs(Ps.mean(1) - Pl.mean(1)))),
            "med_mean_diff": float(np.median(np.abs(Ps.mean(1) - Pl.mean(1)))),
            "max_q_diff": float(np.max(np.abs(qs - ql))),
            "rhat_max_std": float(sp.get("_lr_rhat", np.nan))}


# ======================= APPROXIMATIONS (PyTorch) =======================
def fit_approximations(sp, H=16, prior_sd=1.0, seed=0, splits=("test", "cal", "shift"),
                       methods=("map", "ensemble", "mc_dropout", "mfvi", "laplace",
                                "swag", "evidential")):
    torch.manual_seed(seed); np.random.seed(seed)
    N = sp["n_bnn"]; F = sp["n_feat"]; pv = prior_sd ** 2; WD = 1.0 / (N * pv)
    Xtr = torch.tensor(sp["X_train"][:N]); ytr = torch.tensor(sp["y_train"][:N], dtype=torch.float32)
    EV = {s: torch.tensor(sp[f"X_{s}"]) for s in splits}
    bce = nn.BCEWithLogitsLoss()

    def mlp(drop=0.0):
        return nn.Sequential(nn.Linear(F, H), nn.Tanh(), nn.Dropout(drop), nn.Linear(H, 1))

    def train(model, X, y, epochs=400, lr=0.05, wd=WD, opt_cls=torch.optim.Adam):
        opt = opt_cls(model.parameters(), lr=lr, weight_decay=wd)
        for _ in range(epochs):
            opt.zero_grad(); bce(model(X).squeeze(-1), y).backward(); opt.step()
        return model

    @torch.no_grad()
    def pr(model, X):
        return torch.sigmoid(model(X).squeeze(-1)).numpy()

    out = {}

    if "map" in methods:
        torch.manual_seed(seed); mp = train(mlp(), Xtr, ytr)
        out["map"] = {s: pr(mp, X)[None] for s, X in EV.items()}
    else:
        mp = None

    if "ensemble" in methods:
        ens = {s: [] for s in EV}
        for k in range(20):
            torch.manual_seed(1000 * seed + 100 + k); mk = train(mlp(), Xtr, ytr)
            for s, X in EV.items():
                ens[s].append(pr(mk, X))
        out["ensemble"] = {s: np.stack(v) for s, v in ens.items()}

    if "mc_dropout" in methods:
        torch.manual_seed(seed + 1); md = train(mlp(0.2), Xtr, ytr); md.train()
        with torch.no_grad():
            out["mc_dropout"] = {s: np.stack([torch.sigmoid(md(X).squeeze(-1)).numpy()
                                              for _ in range(50)]) for s, X in EV.items()}

    if "mfvi" in methods:
        out["mfvi"] = _mfvi(Xtr, ytr, EV, F, H, pv, seed + 2)

    if "laplace" in methods:
        base = mp if mp is not None else train(mlp(), Xtr, ytr)
        out["laplace"] = _laplace(base, Xtr, EV, H, pv, seed + 3)

    if "swag" in methods:
        out["swag"] = _swag(mlp, Xtr, ytr, EV, WD, bce, seed + 4)

    if "evidential" in methods:
        out["evidential"] = _evidential(Xtr, ytr, EV, F, H, WD, seed + 5)

    return out


def _mfvi(Xtr, ytr, EV, F, H, pv, seed):
    class VIL(nn.Module):
        def __init__(s, i, o):
            super().__init__()
            s.wm = nn.Parameter(torch.randn(i, o) * 0.1); s.wr = nn.Parameter(torch.full((i, o), -3.0))
            s.bm = nn.Parameter(torch.zeros(o)); s.br = nn.Parameter(torch.full((o,), -3.0))

        def forward(s, x):
            ws, bs = F_.softplus(s.wr), F_.softplus(s.br)
            w = s.wm + ws * torch.randn_like(ws); b = s.bm + bs * torch.randn_like(bs)
            s.kl = s._kl(s.wm, ws) + s._kl(s.bm, bs); return x @ w + b

        def _kl(s, m, sd):
            return (0.5 * (sd**2 + m**2) / pv - torch.log(sd) + 0.5 * np.log(pv) - 0.5).sum()

    class VIM(nn.Module):
        def __init__(s):
            super().__init__(); s.l1 = VIL(F, H); s.l2 = VIL(H, 1)

        def forward(s, x):
            o = s.l2(torch.tanh(s.l1(x))); s.kl = s.l1.kl + s.l2.kl; return o.squeeze(-1)

    torch.manual_seed(seed); vi = VIM(); opt = torch.optim.Adam(vi.parameters(), lr=0.02)
    for _ in range(1500):
        opt.zero_grad()
        (nn.BCEWithLogitsLoss(reduction="sum")(vi(Xtr), ytr) + vi.kl).backward(); opt.step()
    with torch.no_grad():
        return {s: np.stack([torch.sigmoid(vi(X)).numpy() for _ in range(50)]) for s, X in EV.items()}


def _laplace(base, Xtr, EV, H, pv, seed):
    def feat(X):
        h = torch.tanh(base[0](X)).detach().numpy()
        return np.concatenate([h, np.ones((h.shape[0], 1))], axis=1)
    Phi = feat(Xtr)
    th = np.concatenate([base[3].weight.detach().numpy().ravel(), base[3].bias.detach().numpy().ravel()])
    p = 1.0 / (1.0 + np.exp(-(Phi @ th)))
    Hm = (Phi * (p * (1 - p))[:, None]).T @ Phi + (1.0 / pv) * np.eye(H + 1)
    th_s = np.random.default_rng(seed).multivariate_normal(th, np.linalg.inv(Hm), size=50)
    return {s: (1.0 / (1.0 + np.exp(-(feat(X) @ th_s.T)))).T for s, X in EV.items()}


def _swag(mlp, Xtr, ytr, EV, WD, bce, seed, rank=20):
    """Full SWAG: low-rank-plus-diagonal Gaussian from the SGD trajectory
    (Maddox et al. 2019). Sample theta = mean + (1/sqrt2) diag^{1/2} z1
    + (1/sqrt(2(K-1))) D z2, with D the mean-subtracted deviation matrix."""
    torch.manual_seed(seed); sw = mlp()
    opt = torch.optim.SGD(sw.parameters(), lr=0.05, momentum=0.9, weight_decay=WD)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xtr, ytr), batch_size=128, shuffle=True)
    for _ in range(150):
        for xb, yb in loader:
            opt.zero_grad(); bce(sw(xb).squeeze(-1), yb).backward(); opt.step()
    snaps = []
    for _ in range(60):
        for xb, yb in loader:
            opt.zero_grad(); bce(sw(xb).squeeze(-1), yb).backward(); opt.step()
        snaps.append(torch.cat([p.detach().flatten() for p in sw.parameters()]).clone())
    W = torch.stack(snaps); mean = W.mean(0)
    diag = torch.clamp((W ** 2).mean(0) - mean ** 2, min=1e-6)      # diagonal component
    Dmat = (W[-rank:] - mean)                                       # (K, P) low-rank deviations
    K = Dmat.shape[0]
    shapes = [p.shape for p in sw.parameters()]; sizes = [p.numel() for p in sw.parameters()]
    res = {s: [] for s in EV}
    for _ in range(50):
        z1 = torch.randn_like(mean); z2 = torch.randn(K)
        samp = (mean + diag.sqrt() * z1 / math.sqrt(2.0)
                + (Dmat.t() @ z2) / math.sqrt(2.0 * (K - 1)))
        off = 0
        with torch.no_grad():
            for p, sh, sz in zip(sw.parameters(), shapes, sizes):
                p.copy_(samp[off:off + sz].view(sh)); off += sz
            for s, X in EV.items():
                res[s].append(torch.sigmoid(sw(X).squeeze(-1)).numpy())
    return {s: np.stack(v) for s, v in res.items()}


def _evidential(Xtr, ytr, EV, F, H, WD, seed):
    torch.manual_seed(seed)
    edl = nn.Sequential(nn.Linear(F, H), nn.Tanh(), nn.Linear(H, 2))
    opt = torch.optim.Adam(edl.parameters(), lr=0.02, weight_decay=WD)
    y1h = F_.one_hot(ytr.long(), 2).float()
    for ep in range(400):
        opt.zero_grad()
        alpha = F_.relu(edl(Xtr)) + 1.0; S = alpha.sum(1, keepdim=True)
        err = ((y1h - alpha / S) ** 2).sum(1)
        var = (alpha * (S - alpha) / (S * S * (S + 1))).sum(1)
        at = y1h + (1 - y1h) * alpha
        kl = (torch.lgamma(at.sum(1)) - torch.lgamma(at).sum(1)
              + ((at - 1) * (torch.digamma(at) - torch.digamma(at.sum(1, keepdim=True)))).sum(1))
        ((err + var + min(1.0, ep / 200) * kl).mean()).backward(); opt.step()
    rng = np.random.default_rng(seed); res = {}
    with torch.no_grad():
        for s, X in EV.items():
            a = (F_.relu(edl(X)) + 1.0).numpy()
            res[s] = np.stack([rng.beta(a[:, 1], a[:, 0]) for _ in range(50)])
    return res


# ======================= METRICS =======================
def fidelity(P, P_ref):
    rm, re = P_ref.mean(0), P_ref.var(0)
    Pw = P_ref[np.linspace(0, P_ref.shape[0] - 1, 400).astype(int)]
    m, epi = P.mean(0), P.var(0)
    rho = float(spearmanr(epi, re).statistic) if (P.shape[0] > 1 and epi.std() > 0) else np.nan
    cov = np.nan
    if P.shape[0] >= 20:
        lo, hi = np.percentile(P, [2.5, 97.5], axis=0)
        cov = float(((rm >= lo) & (rm <= hi)).mean())
    return dict(mae_mean=float(np.abs(m - rm).mean()), epi_spearman=rho,
                epi_ratio=float(epi.mean() / re.mean()),
                w1=float(np.mean([wasserstein_distance(Pw[:, i], P[:, i]) for i in range(P.shape[1])])),
                ref_mean_coverage=cov)


def nll(p, y, eps=1e-7):
    """Binary negative log-likelihood of predictive probabilities p."""
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def escalation_eff(ref_cal, ref_split, y_cal, y, epi, b=0.2):
    """Policy-B (shared HMC-mean classifier) escalation, as in scripts/run_deferral.py.
    Returns (retained errors, reference-policy efficiency) when the top-b fraction by `epi`
    is escalated. ref_cal/ref_split are HMC draws (S, n); epi is the method's per-case score."""
    tau = np.quantile(ref_cal.mean(0), 1.0 - (y_cal == 1).mean())
    pred = (ref_split.mean(0) >= tau).astype(int)
    wrong = pred != y; n = len(y); k = int(round(b * n))
    keep = lambda u: np.ones(n, bool) if k == 0 else ~np.isin(np.arange(n), np.argsort(-u)[:k])
    base, r_ref, r_m = wrong.sum(), (wrong & keep(ref_split.var(0))).sum(), (wrong & keep(epi)).sum()
    return int(r_m), float((base - r_m) / (base - r_ref)) if base > r_ref else np.nan


def _ece(p, y, nb=15):
    conf = np.maximum(p, 1 - p); cor = ((p > 0.5).astype(int) == y).astype(float)
    bins = np.linspace(0, 1, nb + 1); e = 0.0
    for i in range(nb):
        mm = (conf > bins[i]) & (conf <= bins[i + 1])
        if mm.sum() > 0:
            e += mm.mean() * abs(cor[mm].mean() - conf[mm].mean())
    return float(e)


def trust(p, y, groups):
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    conf = np.maximum(p, 1 - p); err = ((p > 0.5).astype(int) != y).astype(float)
    order = np.argsort(-conf)
    aurc = float((np.cumsum(err[order]) / (np.arange(len(y)) + 1)).mean())
    eces = {g: _ece(p[groups == g], y[groups == g])
            for g in np.unique(groups) if (groups == g).sum() >= 50}
    v = list(eces.values())
    return dict(acc=float(((p > 0.5) == y).mean()), auroc=float(roc_auc_score(y, p)),
                nll=float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
                brier=float(np.mean((p - y) ** 2)), ece=_ece(p, y), aurc=aurc,
                subgroup_ece_gap=(max(v) - min(v)) if v else np.nan,
                worst_group_ece=max(v) if v else np.nan)
