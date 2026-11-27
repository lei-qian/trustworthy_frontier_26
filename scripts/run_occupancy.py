"""Occupancy Detection (UCI 357): the edge-sensing task of the audit.

Infer office occupancy from a three-channel ambient sensor node (temperature, humidity,
CO2), with a natural deployment shift (a later recording week). See load_occupancy() in
src/uq_lib.py for the split, embargo and feature selection.

Caches the seed-0 draws in the same format as make_artifacts.py, so run_deferral.py and
notebooks 09-15 can read them, and writes a five-seed fidelity and downstream table.

Writes:
  artifacts/occupancy_splits.npz    (y_* + subgroup arrays)
  artifacts/ref_bnn_occupancy.npz   (prob_test/prob_cal/prob_shift + diagnostics)
  artifacts/approx_occupancy.npz    ({method}__{split} sample matrices, seed 0)
  results/occupancy.csv             (per method/split/seed fidelity + downstream metrics)
  results/occupancy_diag.csv        (HMC reference diagnostics)

Usage:  python scripts/run_occupancy.py
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import uq_lib as L

ART, RES = ROOT / "artifacts", ROOT / "results"

SIZES = (2500, 800, 1500, 1500)          # same split sizes as SUPPORT2
SPLITS = ("test", "cal", "shift")
EVAL = ("test", "shift")
METHODS = ["map", "ensemble", "mc_dropout", "mfvi", "laplace", "swag", "evidential"]
N_SEEDS = 5
DRAWS = TUNE = 1000

t0 = time.time()
def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def main():
    ART.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    log("loading Occupancy Detection ...")
    ds = L.load_occupancy()
    log(f"  features={ds['feat_names']}  rows={ds['X'].shape[0]} "
        f"(in-domain {(ds['domain']==0).sum()}, shift {(ds['domain']==1).sum()})")

    sp = L.make_splits_domain(ds, sizes=SIZES, n_bnn=2000)
    log("  splits: " + "  ".join(
        f"{s}={len(sp['y_'+s])}(pos {sp['y_'+s].mean():.3f})" for s in ("train",) + SPLITS))

    np.savez(ART / "occupancy_splits.npz",
             **{f"y_{s}": sp[f"y_{s}"] for s in SPLITS},
             **{f"race_{s}": sp[f"race_{s}"] for s in SPLITS},
             n_feat=sp["n_feat"], n_bnn=sp["n_bnn"])

    log(f"sampling HMC reference (4 chains x {DRAWS} draws, {TUNE} tune) ...")
    ref = L.bnn_reference(sp, H=16, prior_sd=1.0, draws=DRAWS, tune=TUNE, splits=SPLITS)
    log(f"  DONE  rhat_max={ref['fn_rhat_max']:.4f}  ess_min={ref['fn_ess_min']:.0f}  "
        f"div={ref['divergences']}  bfmi={ref['bfmi_min']:.2f}-{ref['bfmi_max']:.2f}  "
        f"drift250={ref['draw_sens_250']:.4f}")

    np.savez(ART / "ref_bnn_occupancy.npz",
             fn_rhat_max=ref["fn_rhat_max"], fn_rhat_med=ref["fn_rhat_med"],
             **{f"prob_{s}": ref[f"prob_{s}"] for s in SPLITS})

    pd.DataFrame([{k: ref[k] for k in
                   ["fn_rhat_max", "fn_rhat_med", "fn_ess_min", "fn_ess_med", "divergences",
                    "bfmi_min", "bfmi_max", "draw_sens_250", "draw_sens_500"]}]
                 ).to_csv(RES / "occupancy_diag.csv", index=False)

    rows = []
    for s in EVAL:                                    # reference's own downstream numbers
        t = L.trust(ref[f"prob_{s}"].mean(0), sp[f"y_{s}"], sp[f"race_{s}"])
        rows.append(dict(dataset="occupancy", seed=-1, method="REFERENCE", split=s,
                         epi_ratio=1.0, w1=0.0, ref_mean_coverage=np.nan,
                         epi_spearman=1.0, mae_mean=0.0,
                         **{k: t[k] for k in ["acc", "auroc", "ece", "aurc", "worst_group_ece"]}))
        log(f"  REF {s}: auroc={t['auroc']:.3f} acc={t['acc']:.3f} "
            f"ece={t['ece']:.3f} aurc={t['aurc']:.3f}")

    for seed in range(N_SEEDS):
        ap = L.fit_approximations(sp, H=16, prior_sd=1.0, seed=seed,
                                  splits=SPLITS, methods=tuple(METHODS))
        if seed == 0:
            np.savez(ART / "approx_occupancy.npz",
                     **{f"{m}__{s}": ap[m][s].astype("float32") for m in ap for s in SPLITS})
        for s in EVAL:
            for m in METHODS:
                P = ap[m][s]
                r = dict(dataset="occupancy", seed=seed, method=m, split=s)
                r.update(L.fidelity(P, ref[f"prob_{s}"]))
                t = L.trust(P.mean(0), sp[f"y_{s}"], sp[f"race_{s}"])
                r.update({k: t[k] for k in ["acc", "auroc", "ece", "aurc", "worst_group_ece"]})
                rows.append(r)
        pd.DataFrame(rows).to_csv(RES / "occupancy.csv", index=False)      # checkpoint
        log(f"  seed {seed} done")

    df = pd.DataFrame(rows)
    log("\n=== five-seed means (test) ===")
    log(df[(df.split == "test")].groupby("method")[
        ["epi_ratio", "epi_spearman", "w1", "ref_mean_coverage", "ece", "aurc", "auroc"]
    ].mean().round(3).to_string())
    log("\n=== five-seed means (shift) ===")
    log(df[(df.split == "shift")].groupby("method")[
        ["epi_ratio", "epi_spearman", "w1", "ref_mean_coverage", "ece", "aurc", "auroc"]
    ].mean().round(3).to_string())
    log("OCCUPANCY DONE")


if __name__ == "__main__":      # required: PyMC spawns chain workers on Windows
    main()
