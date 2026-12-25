"""Forecasts 1, 20 and 100 recordings ahead: proposed method, gradient boosting and the methods without training bearings.

Settings of the compared methods are selected on the training bearings only (Section 5.4). Run time: about 20 min."""

import numpy as np
import pandas as pd

from common import BEARINGS, HELD_OUT, RESULTS, SELECTION, late_error, load_paderborn, save_forecasts, training_bearings

from aset import baselines as bl
from aset import learned
from aset.method import ASET

HORIZONS = (1, 20, 100)
data = load_paderborn()
x = {b: data[b].conditions for b in BEARINGS}
y = {b: data[b].level for b in BEARINGS}
power = {b: data[b].band_power(2) for b in BEARINGS}
out = {}


chosen = []


def tuned(horizon, method, candidates):
    """Store the forecasts of one method. candidates: {setting: {bearing: forecast}}.

    The setting used for a bearing has the lowest mean error over the training bearings."""
    error = {c: {b: late_error(p[b], y[b]) for b in SELECTION} for c, p in candidates.items()}
    for b in BEARINGS:
        best = min(candidates, key=lambda c: np.mean([error[c][k] for k in training_bearings(b)]))
        out[horizon, method, b] = candidates[best][b]
        chosen.append(dict(horizon=horizon, method=method, bearing=b, setting=best))


def each(function):
    return {b: function(b) for b in BEARINGS}


WINDOWS = (3, 5, 10, 20, 40)
PENALTIES = (0.3, 3.0, 30.0)
proposed = each(lambda b: ASET().fit(x[b], y[b]))
corrections = {
    "No correction": each(lambda b: np.zeros_like(y[b])),
    "Fixed correction": each(lambda b: bl.linear_correction(x[b], y[b])),
    "Quadratic law": each(lambda b: bl.quadratic_correction(x[b], y[b])),
    "Gaussian process": each(lambda b: bl.gaussian_process_correction(x[b], y[b])),
}
neural = {a: each(lambda b: bl.neural_correction(x[b], y[b], a)) for a in PENALTIES}

for h in HORIZONS:
    for b in BEARINGS:
        out[h, "Proposed", b] = proposed[b].forecast(h)
    for m, f in corrections.items():
        tuned(h, m, {w: each(lambda b: bl.track_level(y[b], f[b], h, w)) for w in WINDOWS})
    tuned(h, "Neural map", {(a, w): each(lambda b: bl.track_level(y[b], neural[a][b], h, w)) for a in PENALTIES for w in WINDOWS})
    tuned(h, "Band-wise line", {w: each(lambda b: bl.band_line(x[b], power[b], h, w)) for w in WINDOWS})
    tuned(h, "Moving regression", {w: each(lambda b: bl.moving_regression(x[b], y[b], h, w)) for w in (6, 8, 10, 15, 20, 40)})
    tuned(
        h,
        "Recursive least squares",
        {f: each(lambda b: bl.recursive_least_squares(x[b], y[b], h, f)) for f in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)},
    )
    members = each(lambda b: bl.least_squares_bank(x[b], y[b], h))
    tuned(h, "Least-squares bank", {s: each(lambda b: bl.combine(members[b], y[b], h, *s)) for s in bl.WEIGHTING})
    base = each(lambda b: bl.fixed_correction(x[b], y[b], h))
    features = each(lambda b: learned.boosting_features(x[b], y[b], power[b], data[b].temperature, base[b], h))
    held_out_model = learned.train_boosting(features, SELECTION, y, h)
    for b in BEARINGS:
        model = held_out_model if b in HELD_OUT else learned.train_boosting(features, training_bearings(b), y, h)
        out[h, "Gradient boosting", b] = learned.boosting_forecast(model, features[b], h)
    save_forecasts("forecasts", out, y)
    print(f"horizon {h} done", flush=True)
pd.DataFrame(chosen).to_csv(RESULTS / "selected_settings.csv", index=False)
print(pd.DataFrame(chosen).groupby(["horizon", "method"]).setting.value_counts().to_string())
table = pd.read_csv(RESULTS / "forecasts.csv").pivot_table(index="method", columns="horizon", values="mae")
print(table.round(4).to_string())
