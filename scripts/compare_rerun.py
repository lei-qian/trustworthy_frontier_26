"""Compare results_rerun/ (the from-scratch rerun written by rerun_figure_inputs.py)
with results/ (the files behind the paper's tables and figures).

Two levels are reported for each file:
  per-row     largest absolute difference across every seed/method/split row
  seed-mean   largest difference in the five-seed means, which is what the paper prints;
              anything above TOL would change a printed value

Usage:  python scripts/compare_rerun.py
Writes: results_rerun/compare_summary.csv
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD, NEW = ROOT / "results", ROOT / "results_rerun"
TOL = 0.005
FID = ["epi_ratio", "w1", "ref_mean_coverage", "epi_spearman",
       "acc", "auroc", "ece", "aurc", "worst_group_ece"]

out = []


def diff(label, old, new, keys, cols, level):
    m = old.merge(new, on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    missing = int((m["_merge"] != "both").sum())
    m = m[m["_merge"] == "both"]
    for c in cols:
        a, b = m[f"{c}_old"].astype(float), m[f"{c}_new"].astype(float)
        both_nan = a.isna() & b.isna()
        d = (a - b).abs().where(~both_nan, 0.0)
        worst = d.idxmax() if d.notna().any() and len(d) else None
        where = "" if worst is None else "/".join(str(m.loc[worst, k]) for k in keys)
        out.append(dict(file=label, level=level, metric=c, n=len(m), unmatched_rows=missing,
                        max_abs_diff=float(d.max()) if len(d) else np.nan,
                        n_over_tol=int((d > TOL).sum()), worst_at=where))


def seedmean(df):
    return (df[df.seed >= 0].groupby(["dataset", "method", "split"])
            .mean(numeric_only=True).reset_index().drop(columns="seed"))


def compare_perseed(fname):
    if not (NEW / fname).exists():
        print(f"  [{fname}: not in results_rerun, skipped]"); return
    o, n = pd.read_csv(OLD / fname), pd.read_csv(NEW / fname)
    cols = [c for c in FID if c in o.columns and c in n.columns]
    diff(fname, o, n, ["dataset", "seed", "method", "split"], cols, "per-row")
    diff(fname, seedmean(o), seedmean(n), ["dataset", "method", "split"], cols, "seed-mean")
    r_o, r_n = o[o.method == "REFERENCE"], n[n.method == "REFERENCE"]
    diff(fname, r_o, r_n, ["dataset", "split"], ["acc", "auroc", "ece", "aurc"], "reference")


print("comparing results_rerun/ against results/ ...")
compare_perseed("perseed_full.csv")
compare_perseed("perseed_acs.csv")
compare_perseed("occupancy.csv")

if (NEW / "deferral.csv").exists():
    o, n = pd.read_csv(OLD / "deferral.csv"), pd.read_csv(NEW / "deferral.csv")
    diff("deferral.csv", o, n, ["dataset", "split", "method", "budget"],
         ["base_err_shared", "retained_err_B", "efficiency_B"], "per-row")

if (NEW / "conformal.csv").exists():
    o, n = pd.read_csv(OLD / "conformal.csv"), pd.read_csv(NEW / "conformal.csv")
    diff("conformal.csv", o, n, ["dataset", "split"], ["coverage", "set_size"], "per-row")

if (NEW / "width.csv").exists():
    # the old sweep lived in two files: widths 8/16/32 in ablation.csv, 64/128 in width_ext.csv
    a = pd.read_csv(OLD / "ablation.csv"); a = a[a.axis == "width"]
    b = pd.read_csv(OLD / "width_ext.csv")
    o = pd.concat([a, b], ignore_index=True)
    n = pd.read_csv(NEW / "width.csv")
    for df in (o, n):
        df["value"] = df["value"].astype(int)
    cols = ["epi_ratio", "w1", "ref_mean_coverage", "epi_spearman", "fn_rhat_max"]
    diff("width.csv", o, n, ["value", "method", "split"], cols, "per-row")

if not out:
    sys.exit("no rerun files found in results_rerun/; run scripts/rerun_figure_inputs.py first")

S = pd.DataFrame(out)
S.to_csv(NEW / "compare_summary.csv", index=False)
pd.set_option("display.width", 200)
for (f, lvl), g in S.groupby(["file", "level"], sort=False):
    flag = "  <-- differs" if (g.n_over_tol > 0).any() else ""
    print(f"\n{f}  [{lvl}]  rows={int(g.n.iloc[0])}  unmatched={int(g.unmatched_rows.iloc[0])}{flag}")
    for _, r in g.iterrows():
        print(f"    {r.metric:18s} max|diff|={r.max_abs_diff:9.5f}  over-tol={r.n_over_tol:4d}"
              f"   worst at {r.worst_at}")
print(f"\nsummary written to {NEW / 'compare_summary.csv'}")
