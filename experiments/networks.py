"""Forecasts of the GRU and the transformer, three seeds each. Run time: about 3 h on one CPU core.

Usage: python experiments/networks.py [horizon ...]   (default: 1 20 100)"""

import sys

import numpy as np

from common import (
    BEARINGS,
    HELD_OUT,
    SELECTION,
    late_error,
    load_paderborn,
    read_forecasts,
    save_forecasts,
    training_bearings,
)

from aset import baselines as bl
from aset import learned

horizons = [int(a) for a in sys.argv[1:]] or [1, 20, 100]
data = load_paderborn()
x = {b: data[b].conditions for b in BEARINGS}
y = {b: data[b].level for b in BEARINGS}
out = read_forecasts("forecasts_networks")
for h in horizons:
    fixed = {b: bl.fixed_correction(x[b], y[b], h) for b in BEARINGS}
    inputs = {b: learned.network_inputs(x[b], y[b], data[b].band_power(2), data[b].temperature, fixed[b], h) for b in BEARINGS}
    for kind, name in (("gru", "GRU"), ("transformer", "Transformer")):
        held_out_models = learned.train_networks(kind, inputs, SELECTION, y, fixed, h)
        for b in BEARINGS:
            models = held_out_models if b in HELD_OUT else learned.train_networks(kind, inputs, training_bearings(b), y, fixed, h)
            out[h, name, b] = learned.ensemble_forecast(models, inputs[b], fixed[b], h)
        save_forecasts("forecasts_networks", out, y)
        print(h, name, round(np.mean([late_error(out[h, name, b], y[b]) for b in BEARINGS]), 4), flush=True)
