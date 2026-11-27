"""Escalation (deferral) experiment at fixed review budgets.

Use case: a review team can check only a fraction b of cases. The model escalates its
b% most uncertain cases (ranked by epistemic uncertainty) to human review and decides
the rest automatically. The question is how many errors a fixed review budget removes
from the automatically decided cohort, which depends on whether the method escalates
the cases the model actually gets wrong.

This isolates the consequence of the epistemic rank correlation rho:

  Panel B (mechanism isolation, primary): a single shared classifier (the HMC reference
    posterior mean) is held fixed, so every method has identical predictions, accuracy
    and calibration. Only the escalation ranking varies, by each method's epistemic
    uncertainty.

  Panel A (deployment setting, secondary): each method classifies with its own posterior
    mean and escalates by its own epistemic uncertainty.

Metrics (on the retained, automatically decided cohort, at review budget b):
  - retained errors: misclassifications remaining after escalating the top b%;
  - reference-policy efficiency: the fraction of the error reduction obtained by the
    HMC-reference ranking that method m achieves at the same budget;
  - reference-set agreement (Jaccard): overlap of method m's escalated set with the
    HMC-reference set.

Operating point: the decision threshold is set so that the predicted-positive rate on
the calibration set equals the calibration-set prevalence, then frozen for the test and
shift cohorts. Runs on cached draws only (no torch or PyMC).

Reads (per dataset in DATASETS): artifacts/approx_<ds>.npz, artifacts/ref_bnn[_<ds>].npz,
        artifacts/<ds>_splits.npz   (from make_artifacts.py and run_occupancy.py)
Writes: results/deferral.csv (all datasets, with a `dataset` column) and prints tables

Usage:  python scripts/run_deferral.py
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
ART, RES = ROOT / "artifacts", ROOT / "results"

# dataset -> (approx file, reference file, splits file)
DATASETS = {
    "diabetes130": ("approx_diabetes130.npz", "ref_bnn.npz", "diabetes130_splits.npz"),
    "support2": ("approx_support2.npz", "ref_bnn_support2.npz", "support2_splits.npz"),
    "occupancy": ("approx_occupancy.npz", "ref_bnn_occupancy.npz", "occupancy_splits.npz"),
}

METHODS = ["mfvi", "mc_dropout", "ensemble", "evidential", "swag", "laplace", "map"]
BUDGETS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
ORDER = ["REFERENCE"] + METHODS


def thr_at_prev(pbar, prev):
    return np.quantile(pbar, 1.0 - prev)


def escalate(uncert, b, n):
    esc = np.zeros(n, dtype=bool)
    if b > 0:
        esc[np.argsort(-uncert)[: int(round(b * n))]] = True
    return esc


def retained_errors(pred, y, esc):
    ret = ~esc
    return int(((pred != y) & ret).sum())


def deferral_for_dataset(name):
    approx_f, ref_f, spl_f = DATASETS[name]
    approx = np.load(ART / approx_f)
    ref = np.load(ART / ref_f)
    spl = np.load(ART / spl_f, allow_pickle=True)
    rows = []
    for split in ["test", "shift"]:
        y = spl[f"y_{split}"]
        n = len(y)
        # Choose the operating point without looking at evaluation labels.
        prev = (spl["y_cal"] == 1).mean()

        # shared reference classifier (Panel B)
        R = ref[f"prob_{split}"]
        ref_pbar, ref_epi = R.mean(0), R.var(0)
        tau_ref = thr_at_prev(ref["prob_cal"].mean(0), prev)
        ref_pred = (ref_pbar >= tau_ref).astype(int)
        base_err = retained_errors(ref_pred, y, np.zeros(n, bool))

        # Comparator policy: the HMC reference escalates by its own uncertainty.
        ref_policy = {b: escalate(ref_epi, b, n) for b in BUDGETS}
        ref_policy_err = {b: retained_errors(ref_pred, y, ref_policy[b]) for b in BUDGETS}

        for m in ORDER:
            if m == "REFERENCE":
                epi, rho, degen = ref_epi, 1.0, False
                S_pbar, tau_A = ref_pbar, tau_ref
            else:
                S = approx[f"{m}__{split}"]
                epi = S.var(0)
                degen = epi.max() < 1e-12          # MAP: no epistemic component
                rho = np.nan if degen else spearmanr(epi, ref_epi).correlation
                S_pbar = S.mean(0)
                tau_A = thr_at_prev(approx[f"{m}__cal"].mean(0), prev)

            predA = (S_pbar >= tau_A).astype(int)
            baseA = retained_errors(predA, y, np.zeros(n, bool))

            for b in BUDGETS:
                # ranking score (MAP falls back to low predictive confidence)
                uB = (-np.abs(ref_pbar - tau_ref)) if degen else epi
                uA = (-np.abs(S_pbar - tau_A)) if degen else epi
                escB, escA = escalate(uB, b, n), escalate(uA, b, n)
                errB = retained_errors(ref_pred, y, escB)
                errA = retained_errors(predA, y, escA)
                # Efficiency relative to the HMC-reference ranking.
                denom = base_err - ref_policy_err[b]
                eff = np.nan if (b == 0 or denom <= 0) else (base_err - errB) / denom
                jac = ((escB & ref_policy[b]).sum() /
                       max((escB | ref_policy[b]).sum(), 1)) if b > 0 else np.nan
                rows.append(dict(dataset=name, split=split, method=m, budget=b, epi_rho=rho,
                                 base_err_shared=base_err, retained_err_B=errB,
                                 efficiency_B=eff, reference_setJaccard_B=jac,
                                 base_err_own=baseA, retained_err_A=errA,
                                 degenerate=degen))
    return pd.DataFrame(rows)


def run():
    RES.mkdir(exist_ok=True)
    frames = []
    for name in DATASETS:
        if not (ART / DATASETS[name][0]).exists():
            print(f"[skip {name}: {DATASETS[name][0]} not found]")
            continue
        df = deferral_for_dataset(name)
        frames.append(df)
        print(f"\n############## {name.upper()} ##############")
        _print(df)
    alldf = pd.concat(frames, ignore_index=True)
    alldf.to_csv(RES / "deferral.csv", index=False)
    print(f"\nwrote {RES / 'deferral.csv'}")


def _print(df):
    for split in ["test", "shift"]:
        sub = df[df.split == split]
        base = sub.base_err_shared.iloc[0]
        ref20 = sub[(sub.method == "REFERENCE") & (sub.budget == 0.20)].retained_err_B.iloc[0]
        print(f"\n===== {split.upper()}  (shared REF classifier: {base} errors with no review; "
              f"HMC-reference review of 20% -> {ref20}) =====")
        print("  Panel B  identical predictions, escalation ranking varies by method")
        print(f"  {'method':<11}{'epi_rho':>8}{'err@10':>8}{'err@20':>8}"
              f"{'eff@20':>8}{'refJac@20':>10}")
        for m in ORDER:
            r = sub[sub.method == m]
            e10 = r[r.budget == 0.10].retained_err_B.iloc[0]
            e20 = r[r.budget == 0.20].retained_err_B.iloc[0]
            eff = r[r.budget == 0.20].efficiency_B.iloc[0]
            jac = r[r.budget == 0.20].reference_setJaccard_B.iloc[0]
            rho = r.epi_rho.iloc[0]
            rho_s = f"{rho:6.2f}" if np.isfinite(rho) else "   -- "
            tag = "  (no epi.)" if r.degenerate.iloc[0] else ""
            print(f"  {m:<11}{rho_s:>8}{e10:>8}{e20:>8}{eff:>8.2f}{jac:>10.2f}{tag}")
        print("  Panel A  own classifier + own ranking: retained errors")
        print(f"  {'method':<11}{'err@0':>7}{'err@10':>8}{'err@20':>8}")
        for m in ORDER:
            r = sub[sub.method == m]
            b0 = r.base_err_own.iloc[0]
            a10 = r[r.budget == 0.10].retained_err_A.iloc[0]
            a20 = r[r.budget == 0.20].retained_err_A.iloc[0]
            print(f"  {m:<11}{b0:>7}{a10:>8}{a20:>8}")


if __name__ == "__main__":
    run()
