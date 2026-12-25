"""Forecast of the vibration spectrum, 32 bands of 1 kHz and two sensors, by the methods without training bearings (Section 6.7)."""

import numpy as np
import pandas as pd

from common import BEARINGS, RESULTS, late_error, load_paderborn, training_bearings

from aset import baselines as bl
from aset.evaluation import compare
from aset.method import ASET

RANGES = ((0, 2), (2, 8), (8, 16), (16, 32), (0, 32))
DB = 20 / np.log(10)
WINDOWS = (3, 5, 10, 20, 40)
data = load_paderborn()
x = {b: data[b].conditions for b in BEARINGS}
y = {b: 0.5 * np.log(data[b].band_power(1).reshape(len(data[b]), 64)) for b in BEARINGS}


def level_methods(correction):
    """Forecasts {(bearing, window)} with a correction fitted on the healthy recordings."""
    fitted = {b: correction(x[b], y[b]) for b in BEARINGS}
    return {(b, w): bl.track_level(y[b], fitted[b], 1, w) for b in BEARINGS for w in WINDOWS}


tuned = {
    "No correction": level_methods(lambda u, v: np.zeros_like(v)),
    "Fixed correction": level_methods(bl.linear_correction),
    "Quadratic law": level_methods(bl.quadratic_correction),
    "Gaussian process": level_methods(bl.gaussian_process_correction),
    "Neural map": {
        (b, (a, w)): p
        for a in (0.3, 3.0, 30.0)
        for (b, w), p in level_methods(lambda u, v: bl.neural_correction(u, v, a, members=3)).items()
    },
    "Moving regression": {(b, w): bl.moving_regression(x[b], y[b], 1, w) for b in BEARINGS for w in (6, 8, 10, 15, 20, 40)},
    "Recursive least squares": {
        (b, f): bl.recursive_least_squares(x[b], y[b], 1, f) for b in BEARINGS for f in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
    },
}
members = {b: bl.least_squares_bank(x[b], y[b], 1) for b in BEARINGS}
tuned["Least-squares bank"] = {(b, s): bl.combine(members[b], y[b], 1, *s) for b in BEARINGS for s in bl.WEIGHTING}
print("candidates of the compared methods done", flush=True)
rows, maps = [], {}
for b in BEARINGS:
    n, p = len(x[b]), {"Proposed": ASET().fit(x[b], y[b]).forecast(1)}
    for m, candidates in tuned.items():
        # setting with the lowest error over the training bearings
        settings = dict.fromkeys(s for _, s in candidates)
        best = min(settings, key=lambda s: np.mean([late_error(candidates[k, s], y[k]) for k in training_bearings(b)]))
        p[m] = candidates[b, best]
    late = np.arange(int(np.ceil(0.8 * n)), n)
    for m, f in p.items():
        error = DB * np.abs(f[late] - y[b][late]).mean(axis=0).reshape(2, 32).mean(axis=0)
        rows += [dict(bearing=b, method=m, band=f"{lo}-{hi}", error_db=error[lo:hi].mean()) for lo, hi in RANGES]
    if b == "B13":
        maps = {m: f[:, :32].astype("f4") for m, f in p.items()}
        maps["Measured"] = y[b][:, :32].astype("f4")
    print(b, "done", flush=True)
rows = pd.DataFrame(rows)
rows.to_csv(RESULTS / "spectrum.csv", index=False)
np.savez_compressed(RESULTS / "spectrum_maps_B13.npz", **maps)
print(rows.pivot_table(index="method", columns="band", values="error_db", sort=False).round(3).to_string())
print(
    pd.DataFrame(compare(rows[rows.band == "0-32"].pivot(index="bearing", columns="method", values="error_db")))
    .T.round(5)
    .to_string()
)
