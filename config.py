# config.py -- project-wide settings, imported by notebooks 09-15
from pathlib import Path

SEED = 20260627                 # data-split / HMC seed used throughout the paper
APPROX_SEEDS = [0, 1, 2, 3, 4]  # approximation seeds

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ART = ROOT / "artifacts"        # cached HMC + surrogate latent-risk draws
RES = ROOT / "results"          # CSV outputs behind the paper's tables and figures
FIG = ROOT / "figures" / "frontiers"
for p in (RES, FIG):
    p.mkdir(parents=True, exist_ok=True)

# dataset -> (surrogate draws, HMC reference draws, labels/subgroups)
DATASETS = {
    "diabetes130": ("approx_diabetes130.npz", "ref_bnn.npz", "diabetes130_splits.npz"),
    "support2": ("approx_support2.npz", "ref_bnn_support2.npz", "support2_splits.npz"),
    "occupancy": ("approx_occupancy.npz", "ref_bnn_occupancy.npz", "occupancy_splits.npz"),
}
METHODS = ["map", "ensemble", "mc_dropout", "mfvi", "laplace", "swag", "evidential"]
LABEL = {"REFERENCE": "HMC", "map": "MAP", "ensemble": "Ensemble", "mc_dropout": "MC-dropout",
         "mfvi": "MFVI", "laplace": "Laplace", "swag": "SWAG", "evidential": "Evidential"}
BUDGET = 0.20                   # headline escalation budget
EPS = 1e-7


def set_seeds(seed=SEED):
    import random, numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
