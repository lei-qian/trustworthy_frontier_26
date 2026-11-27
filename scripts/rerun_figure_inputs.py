"""Rerun from scratch every experiment whose output feeds a figure of the paper, into
results_rerun/ and artifacts_rerun/.

Nothing in results/ or artifacts/ is touched: the rerun is written alongside and compared
with results/ by compare_rerun.py. Each stage is isolated so one failure does not abort
the rest, and every stage checkpoints its CSV.

Stage -> output -> figure(s)
  core       perseed_full.csv (Diabetes-130, SUPPORT2; 5 seeds)   dispersion, fidelity-vs-ECE
  acs        perseed_acs.csv  (ACS Public Coverage; 5 seeds)      dispersion, fidelity-vs-ECE
  occupancy  occupancy.csv + occupancy artifacts (5 seeds)        dispersion, fidelity-vs-ECE, budgets
  artifacts  single-seed .npz for Diabetes-130 and SUPPORT2       (input to deferral)
  deferral   deferral.csv, all budgets, three datasets            budgets, cost-vs-gating
  width      width.csv, H in {8,16,32,64,128} on Diabetes-130     width ablation

Usage:  python scripts/rerun_figure_inputs.py [stage ...]   (default: all, in the order above)
"""
import sys, time, traceback
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_rerun"
ART = ROOT / "artifacts_rerun"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

T0 = time.time()
def log(m):
    print(f"[{time.time()-T0:7.0f}s] {m}", flush=True)


def stage_core():
    import run_core as RV
    RV.RES = RES
    allf, allc, alls = [], [], []
    for name in RV.SPECS:
        t = time.time()
        f, c, s = RV.per_dataset(name)
        allf += f; allc += c; alls += s
        pd.DataFrame(allf).to_csv(RES / "perseed_full.csv", index=False)
        pd.DataFrame(allc).to_csv(RES / "conformal.csv", index=False)
        pd.DataFrame(alls).to_csv(RES / "subgroup.csv", index=False)
        log(f"core: {name} done ({time.time()-t:.0f}s)")


def stage_acs():
    import run_acs
    run_acs.RES = RES
    run_acs.main(n_seeds=5)


def stage_occupancy():
    import run_occupancy
    run_occupancy.RES, run_occupancy.ART = RES, ART
    run_occupancy.main()


def stage_artifacts():
    import make_artifacts
    make_artifacts.ART = ART
    make_artifacts.main()


def stage_deferral():
    import run_deferral
    run_deferral.RES, run_deferral.ART = RES, ART
    run_deferral.run()


def stage_width():
    """All five widths in one sweep. In results/, widths 8/16/32 are in ablation.csv and
    64/128 in width_ext.csv; both use this split, seed and HMC configuration."""
    import uq_lib as L
    import run_experiments as E
    sp = L.make_splits(L.load_diabetes130(), sizes=(5000, 1000, 2000, 2000))
    rows = []
    for H in (8, 16, 32, 64, 128):
        t = time.time(); sp["n_bnn"] = 2000
        ref = L.bnn_reference(sp, H=H, prior_sd=1.0, draws=1000, tune=1000)
        ap = L.fit_approximations(sp, H=H, prior_sd=1.0, seed=0)
        rows += E.eval_config(sp, ref, ap, dict(axis="width", value=H, is_base=(H == 16), H=H,
                                                N=2000, prior_sd=1.0,
                                                fn_rhat_max=ref["fn_rhat_max"]))
        pd.DataFrame(rows).to_csv(RES / "width.csv", index=False)       # checkpoint
        log(f"width: H={H} rhat={ref['fn_rhat_max']:.4f} ({time.time()-t:.0f}s)")


STAGES = {"core": stage_core, "acs": stage_acs, "occupancy": stage_occupancy,
          "artifacts": stage_artifacts, "deferral": stage_deferral, "width": stage_width}


if __name__ == "__main__":      # required: PyMC spawns chain workers on Windows
    RES.mkdir(exist_ok=True); ART.mkdir(exist_ok=True)
    wanted = sys.argv[1:] or list(STAGES)
    status = {}
    for name in wanted:
        log(f"==== stage {name} ====")
        t = time.time()
        try:
            STAGES[name]()
            status[name] = f"ok ({time.time()-t:.0f}s)"
        except Exception:
            traceback.print_exc()
            status[name] = "FAILED"
        log(f"==== stage {name}: {status[name]} ====")
    log("SUMMARY " + "  ".join(f"{k}={v}" for k, v in status.items()))
