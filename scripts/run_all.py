"""Regenerate every script-produced file in results/ and the cached draws in artifacts/.

Stages run in dependency order: artifacts before the analyses that read them. Each stage
is isolated, so one failure does not abort the rest. The full run draws many NUTS
references and is long; run single stages to check one result.

Stage         script                      writes
  core        run_core.py                 perseed_full.csv, conformal.csv, subgroup.csv
  acs         run_acs.py                  perseed_acs.csv
  diagnostics run_diagnostics.py          rerun_diag.csv, rerun_lrcheck.csv
  artifacts   make_artifacts.py           artifacts/ (Diabetes-130, SUPPORT2)
  occupancy   run_occupancy.py            occupancy.csv, occupancy_diag.csv, artifacts/ (occupancy)
  deferral    run_deferral.py             deferral.csv
  controls    run_controls.py             hmc_diag.csv, posthoc_calib.csv, ensemble_variants.csv,
                                          runtime.csv, scatter_diab.npz, sexshift.csv
  experiments run_experiments.py          ablation.csv, multidataset.csv
  width       run_width.py                width_ext.csv
  ablation_ext run_core.py --ablation-ext ablation_ext.csv
  calibration run_calibration.py          calibration.csv
  noise_floor run_noise_floor.py          noise_floor.csv
  splits      run_repeated_splits.py      repeated_splits.csv
  samplesize  run_samplesize_control.py   samplesize_control.csv
  hpsens      run_hpsens.py               hpsens.csv (add --scaling for hmc_scaling.csv)

Notebooks 09-15 write the remaining CSVs in results/ and read artifacts/.

Usage:  python scripts/run_all.py [stage ...]   (default: all, in the order above)
"""
import sys, time, traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _core():
    import run_core; run_core.main()
def _acs():
    import run_acs; run_acs.main(n_seeds=5)
def _diagnostics():
    import run_diagnostics; run_diagnostics.main()
def _artifacts():
    import make_artifacts; make_artifacts.main()
def _occupancy():
    import run_occupancy; run_occupancy.main()
def _deferral():
    import run_deferral; run_deferral.run()
def _controls():
    import run_controls
    run_controls.diagnostics(); run_controls.posthoc_and_variants(); run_controls.sex_shift()
def _experiments():
    import run_experiments; run_experiments.run_multidataset(); run_experiments.run_ablations()
def _width():
    import run_width; run_width.main()
def _ablation_ext():
    import run_core; run_core.ablation_ext()
def _calibration():
    import run_calibration; run_calibration.main()
def _noise_floor():
    import run_noise_floor; run_noise_floor.main()
def _splits():
    import run_repeated_splits; run_repeated_splits.main()
def _samplesize():
    import run_samplesize_control; run_samplesize_control.main()
def _hpsens():
    import run_hpsens; run_hpsens.hp_sensitivity()
    if "--scaling" in sys.argv[1:]:
        run_hpsens.hmc_scaling()


STAGES = {"core": _core, "acs": _acs, "diagnostics": _diagnostics, "artifacts": _artifacts,
          "occupancy": _occupancy, "deferral": _deferral, "controls": _controls,
          "experiments": _experiments, "width": _width, "ablation_ext": _ablation_ext,
          "calibration": _calibration, "noise_floor": _noise_floor, "splits": _splits,
          "samplesize": _samplesize, "hpsens": _hpsens}


if __name__ == "__main__":      # required: PyMC spawns chain workers on Windows
    (Path(__file__).resolve().parents[1] / "results").mkdir(exist_ok=True)
    wanted = [a for a in sys.argv[1:] if not a.startswith("--")] or list(STAGES)
    T0 = time.time(); status = {}
    for name in wanted:
        t = time.time()
        print(f"==== stage {name} ====", flush=True)
        try:
            STAGES[name]()
            status[name] = f"ok ({time.time()-t:.0f}s)"
        except Exception:
            traceback.print_exc()
            status[name] = "FAILED"
        print(f"==== stage {name}: {status[name]} ====", flush=True)
    print(f"SUMMARY ({time.time()-T0:.0f}s) " + "  ".join(f"{k}={v}" for k, v in status.items()))
