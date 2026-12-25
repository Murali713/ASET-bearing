"""Shared helpers of the experiment scripts."""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")

import numpy as np
import pandas as pd

from aset.data import BEARINGS, FIGURES, HELD_OUT, RESULTS, SELECTION, VARYING_SPEED, load_paderborn
from aset.evaluation import late_error

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

METHODS = [
    "Proposed",
    "Least-squares bank",
    "Gradient boosting",
    "Recursive least squares",
    "Moving regression",
    "GRU",
    "Transformer",
    "Band-wise line",
    "Gaussian process",
    "Quadratic law",
    "Fixed correction",
    "Neural map",
    "No correction",
]


def training_bearings(bearing):
    """Selection bearings without the bearing under test."""
    return [b for b in SELECTION if b != bearing]


def save_forecasts(name, forecasts, levels):
    """Store forecasts {(horizon, method, bearing): array} and their late-life error."""
    np.savez_compressed(RESULTS / f"{name}.npz", **{"|".join(map(str, key)): p for key, p in forecasts.items()})
    rows = [dict(horizon=h, method=m, bearing=b, mae=late_error(p, levels[b])) for (h, m, b), p in forecasts.items()]
    pd.DataFrame(rows).to_csv(RESULTS / f"{name}.csv", index=False)


def read_forecasts(name):
    """Forecasts of one file, empty if the file does not exist."""
    path = RESULTS / f"{name}.npz"
    if not path.exists():
        return {}
    with np.load(path) as f:
        return {(int(h), m, b): f[key] for key in f.files for h, m, b in [key.split("|")]}


def load_forecasts():
    return read_forecasts("forecasts") | read_forecasts("forecasts_networks")
