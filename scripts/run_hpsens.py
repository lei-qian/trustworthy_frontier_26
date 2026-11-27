"""One-dimensional hyperparameter sensitivity. Are the less faithful methods structurally
far from the posterior, or only poorly tuned? Sweep each method's key hyperparameter and
measure fidelity to the fixed reference (artifacts/ref_bnn.npz, Diabetes-130, from
make_artifacts.py). Optionally also times HMC as N grows, to show the size ceiling.

Outputs: results/hpsens.csv, results/hmc_scaling.csv (with --scaling)

Usage:  python scripts/run_hpsens.py [--scaling]
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import uq_lib as L

RES = ROOT / "results"
ART = ROOT / "artifacts"


def hp_sensitivity():
    sp = L.make_splits(L.load_diabetes130())                 # deterministic; matches ref_bnn
    ref = np.load(ART / "ref_bnn.npz")["prob_test"]
    F = sp["n_feat"]; N = sp["n_bnn"]
    Xtr = torch.tensor(sp["X_train"][:N]); ytr = torch.tensor(sp["y_train"][:N], dtype=torch.float32)
    Xte = torch.tensor(sp["X_test"]); bce = nn.BCEWithLogitsLoss(); WD = 1.0 / N
    rows = []

    def rec(method, hp, val, P):
        f = L.fidelity(P, ref)
        rows.append(dict(method=method, hp=hp, value=val, epi_ratio=f["epi_ratio"],
                         containment=f["ref_mean_coverage"], w1=f["w1"]))

    def mlp(drop=0.0):
        return nn.Sequential(nn.Linear(F, 16), nn.Tanh(), nn.Dropout(drop), nn.Linear(16, 1))

    def train(m, X, y, epochs=400, lr=0.05, wd=WD, opt=None):
        opt = (opt or torch.optim.Adam)(m.parameters(), lr=lr, weight_decay=wd)
        for _ in range(epochs):
            opt.zero_grad(); bce(m(X).squeeze(-1), y).backward(); opt.step()
        return m

    # --- MC-dropout: sweep dropout rate ---
    for p in [0.05, 0.1, 0.2, 0.3, 0.5]:
        torch.manual_seed(1); md = train(mlp(p), Xtr, ytr); md.train()
        with torch.no_grad():
            P = np.stack([torch.sigmoid(md(Xte).squeeze(-1)).numpy() for _ in range(50)])
        rec("mc_dropout", "dropout_p", p, P)

    # --- Deep ensemble: sweep size K (train 50, take prefixes) ---
    preds = []
    for k in range(50):
        torch.manual_seed(100 + k); mk = train(mlp(), Xtr, ytr)
        with torch.no_grad():
            preds.append(torch.sigmoid(mk(Xte).squeeze(-1)).numpy())
    preds = np.stack(preds)
    for K in [5, 10, 20, 50]:
        rec("ensemble", "size_K", K, preds[:K])

    # --- Last-layer Laplace: sweep prior precision tau (controls width) ---
    torch.manual_seed(0); base = train(mlp(), Xtr, ytr)
    with torch.no_grad():
        feat = lambda X: np.concatenate(
            [torch.tanh(base[0](X)).numpy(), np.ones((X.shape[0], 1))], axis=1)
        Phi = feat(Xtr)
        th = np.concatenate([base[3].weight.numpy().ravel(), base[3].bias.numpy().ravel()])
        p = 1.0 / (1.0 + np.exp(-(Phi @ th)))
        G = (Phi * (p * (1 - p))[:, None]).T @ Phi
        Phe = feat(Xte)
    for tau in [0.05, 0.2, 1.0, 5.0, 20.0]:
        Sig = np.linalg.inv(G + tau * np.eye(G.shape[0]))
        ts = np.random.default_rng(3).multivariate_normal(th, Sig, size=50)
        P = (1.0 / (1.0 + np.exp(-(Phe @ ts.T)))).T
        rec("laplace", "prior_prec_tau", tau, P)

    # --- SWAG: sweep the constant SGD learning rate (controls the stationary spread).
    # Same low-rank-plus-diagonal construction as L._swag, with the learning rate varied.
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xtr, ytr), batch_size=128, shuffle=True)
    for lr in [0.01, 0.05, 0.1, 0.2]:
        torch.manual_seed(4); sw = mlp()
        opt = torch.optim.SGD(sw.parameters(), lr=lr, momentum=0.9, weight_decay=WD)
        for _ in range(150):
            for xb, yb in loader:
                opt.zero_grad(); bce(sw(xb).squeeze(-1), yb).backward(); opt.step()
        snaps = []
        for _ in range(60):
            for xb, yb in loader:
                opt.zero_grad(); bce(sw(xb).squeeze(-1), yb).backward(); opt.step()
            snaps.append(torch.cat([q.detach().flatten() for q in sw.parameters()]).clone())
        W = torch.stack(snaps); mean = W.mean(0)
        diag = torch.clamp((W ** 2).mean(0) - mean ** 2, min=1e-6)
        Dmat = (W[-20:] - mean); K = Dmat.shape[0]
        shapes = [q.shape for q in sw.parameters()]; sizes = [q.numel() for q in sw.parameters()]
        Ps = []
        for _ in range(50):
            z1 = torch.randn_like(mean); z2 = torch.randn(K)
            samp = (mean + diag.sqrt() * z1 / (2 ** 0.5)
                    + (Dmat.t() @ z2) / (2.0 * (K - 1)) ** 0.5)
            off = 0
            with torch.no_grad():
                for q, sh, sz in zip(sw.parameters(), shapes, sizes):
                    q.copy_(samp[off:off + sz].view(sh)); off += sz
                Ps.append(torch.sigmoid(sw(Xte).squeeze(-1)).numpy())
        rec("swag", "sgd_lr", lr, np.stack(Ps))

    pd.DataFrame(rows).to_csv(RES / "hpsens.csv", index=False)
    print("hpsens.csv written", flush=True)


def hmc_scaling():
    ds = L.load_diabetes130()
    sp = L.make_splits(ds, sizes=(20000, 1000, 2000, 2000))
    rows = []
    for N in [1000, 2000, 4000, 8000, 16000]:
        sp["n_bnn"] = N
        t0 = time.time()
        ref = L.bnn_reference(sp, draws=500, tune=1000, splits=("test",))
        dt = time.time() - t0
        rows.append(dict(N=N, seconds=round(dt, 1), fn_rhat_max=round(ref["fn_rhat_max"], 3)))
        print(f"  HMC N={N}: {dt:.0f}s rhat={ref['fn_rhat_max']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(RES / "hmc_scaling.csv", index=False)
    print("hmc_scaling.csv written", flush=True)


if __name__ == "__main__":      # required: PyMC spawns chain workers on Windows
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--scaling", action="store_true", help="also run the (slow, up to ~5 h) HMC scaling sweep")
    args = p.parse_args()
    hp_sensitivity()
    if args.scaling:
        hmc_scaling()
    print("HPSENS DONE", flush=True)
