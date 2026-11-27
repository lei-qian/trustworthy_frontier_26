"""Print the numbers behind the paper's main tables from the CSVs in results/, one block
per table (fidelity, downstream metrics, cross-dataset summary, fidelity-ECE rank
correlation, escalation, post-hoc calibration, subgroups, conformal control, HMC
diagnostics, logistic-regression reference check).

Usage:  python scripts/make_tables.py
"""
import numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "results"
DN = {"map": "MAP", "ensemble": "Ensemble", "mc_dropout": "MC-dropout", "mfvi": "MFVI",
      "laplace": "Laplace", "swag": "SWAG", "evidential": "Evidential", "REFERENCE": "REF"}
ORD = ["MAP", "Ensemble", "MC-dropout", "MFVI", "Laplace", "SWAG", "Evidential"]


def m(df):  # mean over seeds>=0
    return df[df.seed >= 0].groupby(["method", "split"]).mean(numeric_only=True).reset_index()


def load_all():
    pf = pd.read_csv(R / "perseed_full.csv")
    pa = pd.read_csv(R / "perseed_acs.csv")
    pa["dataset"] = "acs"
    return pd.concat([pf, pa], ignore_index=True)


def fidelity_support2(all_):
    print("\n===== fidelity (SUPPORT2): method split | epi_rho epi_ratio w1 RMI =====")
    d = m(all_[all_.dataset == "support2"])
    for sp in ["test", "shift"]:
        for meth in ["map", "ensemble", "mc_dropout", "mfvi", "laplace", "swag", "evidential"]:
            r = d[(d.method == meth) & (d.split == sp)]
            if len(r) == 0: continue
            r = r.iloc[0]
            rho = "N/A" if meth == "map" else f"{r.epi_spearman:.2f}"
            rmi = "N/A" if meth == "map" else f"{r.ref_mean_coverage:.2f}"
            print(f"  {DN[meth]:11s} {sp:5s} | {rho:>4} {r.epi_ratio:5.2f} {r.w1:.3f} {rmi:>4}")


def trust_support2(all_):
    print("\n===== downstream metrics (SUPPORT2): method split | acc auroc ece aurc wg_ece =====")
    d2 = all_[all_.dataset == "support2"]
    ref = d2[d2.method == "REFERENCE"]
    dd = m(d2)
    for sp in ["test", "shift"]:
        rr = ref[ref.split == sp]
        if len(rr): rr = rr.iloc[0]; print(f"  {'REF':11s} {sp:5s} | {rr.acc:.3f} {rr.auroc:.3f} {rr.ece:.3f} {rr.aurc:.3f} {rr.worst_group_ece:.3f}")
        for meth in ["map", "ensemble", "mc_dropout", "mfvi", "laplace", "swag", "evidential"]:
            r = dd[(dd.method == meth) & (dd.split == sp)]
            if len(r) == 0: continue
            r = r.iloc[0]
            print(f"  {DN[meth]:11s} {sp:5s} | {r.acc:.3f} {r.auroc:.3f} {r.ece:.3f} {r.aurc:.3f} {r.worst_group_ece:.3f}")


def multi(all_):
    print("\n===== cross-dataset summary: dataset method | epi_ratio RMI ece aurc (TEST) =====")
    for ds in ["support2", "diabetes130", "acs"]:
        d = m(all_[all_.dataset == ds])
        for meth in ["mfvi", "mc_dropout", "ensemble", "swag", "laplace", "map", "evidential"]:
            r = d[(d.method == meth) & (d.split == "test")]
            if len(r) == 0: continue
            r = r.iloc[0]
            rmi = "N/A" if meth == "map" else f"{r.ref_mean_coverage:.2f}"
            print(f"  {ds:12s} {DN[meth]:11s} | {r.epi_ratio:5.2f} {rmi:>4} {r.ece:.3f} {r.aurc:.3f}")


def corr(all_):
    print("\n===== fidelity-ECE rank correlation: Spearman(w1, ece) across 7 methods, per dataset/split =====")
    from scipy.stats import spearmanr
    for ds in ["diabetes130", "support2", "acs"]:
        d = m(all_[all_.dataset == ds])
        # map_ts (temperature-scaled MAP) is a control, not one of the seven methods;
        # leaving it in silently makes this an 8-point correlation
        d = d[~d.method.isin(["REFERENCE", "map_ts"])]
        assert len(d[d.split == "test"]) == 7, f"{ds}: expected 7 methods"
        row = []
        for sp in ["test", "shift"]:
            s = d[d.split == sp]
            row.append(f"{spearmanr(s.w1, s.ece).statistic:.2f}")
        print(f"  {ds:12s} test={row[0]} shift={row[1]}")


def deferral():
    print("\n===== escalation (budget=0.2): dataset split method | retained_err eff =====")
    d = pd.read_csv(R / "deferral.csv")
    d = d[np.isclose(d.budget, 0.2)]
    for ds in ["support2", "diabetes130"]:
        for sp in ["test", "shift"]:
            print(f"  -- {ds} {sp} (no-review={d[(d.dataset==ds)&(d.split==sp)].base_err_shared.iloc[0]:.0f}) --")
            s = d[(d.dataset == ds) & (d.split == sp)]
            for _, r in s.iterrows():
                nm = DN.get(r.method, r.method)
                print(f"     {nm:11s} err={r.retained_err_B:.0f} eff={r.efficiency_B:.2f}")


def posthoc():
    print("\n===== post-hoc temperature scaling (SUPPORT2 test): method | ece_raw ece_cal RMI_raw RMI_cal aurc =====")
    d = pd.read_csv(R / "posthoc_calib.csv")
    d = d[(d.dataset == "support2") & (d.split == "test")]
    for _, r in d.iterrows():
        nm = DN.get(r.method, r.method)
        cr = "N/A" if pd.isna(r.cov_raw) else f"{r.cov_raw:.2f}"
        cc = "N/A" if pd.isna(r.cov_cal) else f"{r.cov_cal:.2f}"
        print(f"  {nm:11s} {r.ece_raw:.3f} {r.ece_cal:.3f} {cr:>4} {cc:>4} {r.aurc_raw:.3f}")


def subgroup():
    print("\n===== worst-group ECE (shift): dataset method | wg_ece [lo,hi] min_n =====")
    d = pd.read_csv(R / "subgroup.csv"); d = d[d.split == "shift"]
    for _, r in d.iterrows():
        print(f"  {r.dataset:12s} {DN.get(r.method,r.method):11s} {r.worst_group_ece:.2f} [{r.ci_lo:.2f},{r.ci_hi:.2f}] n={r.min_group_n}")


def controls():
    print("\n===== split-conformal control =====")
    print(pd.read_csv(R / "conformal.csv").to_string(index=False))


def diag():
    print("\n===== HMC diagnostics (rank-normalized) =====")
    print(pd.read_csv(R / "rerun_diag.csv").to_string(index=False))


def lrcheck():
    print("\n===== logistic-regression reference check =====")
    print(pd.read_csv(R / "rerun_lrcheck.csv").to_string(index=False))


if __name__ == "__main__":
    a = load_all()
    fidelity_support2(a); trust_support2(a); multi(a); corr(a)
    for f in [deferral, posthoc, subgroup, controls, diag, lrcheck]:
        try: f()
        except Exception as e: print(f"  [{f.__name__} not ready: {e}]")
