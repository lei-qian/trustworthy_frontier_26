"""(A) Width / N / prior-scale ablation on Diabetes-130 and (B) two-dataset, five-seed run.

Writes results/ablation.csv and results/multidataset.csv. Long-running.

Usage:  python scripts/run_experiments.py [ablation] [multidataset]   (default: both)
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


def eval_config(sp, ref, ap, extra):
    rows = []
    for split in SPLITS:
        Pref = ref[f"prob_{split}"]; y = sp[f"y_{split}"]; race = sp[f"race_{split}"]
        for m in METHODS:
            P = ap[m][split]
            r = {**extra, "method": m, "split": split}
            r.update(L.fidelity(P, Pref))
            t = L.trust(P.mean(0), y, race)
            r.update({"ece": t["ece"], "aurc": t["aurc"], "auroc": t["auroc"],
                      "worst_group_ece": t["worst_group_ece"]})
            rows.append(r)
    return rows


# ===================== (A) ABLATIONS (Diabetes-130) =====================
def run_ablations():
    print("=== ABLATIONS ===", flush=True)
    RES.mkdir(exist_ok=True)
    ds = L.load_diabetes130()
    sp = L.make_splits(ds, sizes=(5000, 1000, 2000, 2000))   # large train pool for N arm
    base = dict(H=16, N=2000, prior_sd=1.0)
    grid = ([("width", w, dict(H=w, N=2000, prior_sd=1.0)) for w in (8, 16, 32)]
            + [("n_train", n, dict(H=16, N=n, prior_sd=1.0)) for n in (1000, 2000, 4000)]
            + [("prior_sd", p, dict(H=16, N=2000, prior_sd=p)) for p in (0.5, 1.0, 2.0)])
    rows = []
    for axis, val, cfg in grid:
        t0 = time.time(); sp["n_bnn"] = cfg["N"]
        ref = L.bnn_reference(sp, H=cfg["H"], prior_sd=cfg["prior_sd"], draws=1000, tune=1000)
        ap = L.fit_approximations(sp, H=cfg["H"], prior_sd=cfg["prior_sd"], seed=0)
        rows += eval_config(sp, ref, ap, dict(axis=axis, value=val, is_base=(cfg == base),
                                              H=cfg["H"], N=cfg["N"], prior_sd=cfg["prior_sd"],
                                              fn_rhat_max=ref["fn_rhat_max"]))
        print(f"  {axis}={val}: rhat={ref['fn_rhat_max']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(RES / "ablation.csv", index=False)   # checkpoint
    print("saved ablation.csv", flush=True)


# ===================== (B) MULTI-DATASET + MULTI-SEED =====================
def run_multidataset(n_seeds=5):
    print("=== MULTI-DATASET ===", flush=True)
    RES.mkdir(exist_ok=True)
    specs = {"diabetes130": dict(sizes=(3000, 1000, 2000, 2000)),
             "support2": dict(sizes=(2500, 800, 1500, 1500))}
    rows = []
    for name, sc in specs.items():
        t0 = time.time()
        sp = L.make_splits(L.LOADERS[name](), sizes=sc["sizes"])
        ref = L.bnn_reference(sp, draws=1000, tune=1000)
        # reference's own downstream metrics (the ceiling)
        for split in SPLITS:
            t = L.trust(ref[f"prob_{split}"].mean(0), sp[f"y_{split}"], sp[f"race_{split}"])
            rows.append(dict(dataset=name, seed=-1, method="REFERENCE", split=split,
                             epi_ratio=1.0, w1=0.0, ref_mean_coverage=np.nan,
                             epi_spearman=1.0, mae_mean=0.0, **{k: t[k] for k in
                             ["ece", "aurc", "auroc", "worst_group_ece"]}))
        for seed in range(n_seeds):
            ap = L.fit_approximations(sp, seed=seed)
            for r in eval_config(sp, ref, ap, dict(dataset=name, seed=seed)):
                rows.append(r)
            pd.DataFrame(rows).to_csv(RES / "multidataset.csv", index=False)   # checkpoint
        print(f"  {name}: rhat={ref['fn_rhat_max']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    print("saved multidataset.csv", flush=True)


if __name__ == "__main__":      # required: PyMC spawns chain workers on Windows
    wanted = sys.argv[1:] or ["multidataset", "ablation"]
    if "multidataset" in wanted:
        run_multidataset()
    if "ablation" in wanted:
        run_ablations()
    print("EXPERIMENTS DONE", flush=True)
