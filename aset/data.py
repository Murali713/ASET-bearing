"""Paderborn bearing data: band powers and operating conditions of every recording.

data/paderborn_bands.npz holds, for each bearing, the acceleration power in 64 bands of 500 Hz (0-32 kHz) for the
sensors A and C, the measured speed and loads, the housing temperature and the measurement number.
It is produced from the raw data set by experiments/extract_paderborn.py and experiments/pack_paderborn.py.
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "paderborn_bands.npz"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Bearings used to select the settings of the proposed method, and bearings not used for this selection.
SELECTION = ["B02", "B03", "B04", "B06", "B07", "B08", "B09", "B10", "B11", "B13"]
HELD_OUT = ["B01", "B05", "B12", "B14", "B15", "B17"]
BEARINGS = SELECTION + HELD_OUT
# Bearings with varying speed and a recorded failure: used to measure the speed exponent.
VARYING_SPEED = sorted(SELECTION + ["B12"])
# Damage onset (measurement number) published with the data set.
ONSET = dict(B02=998, B03=562, B04=452, B06=12853, B07=6205, B08=1219, B09=253, B10=2679, B11=931, B12=154, B13=18022)

SPEED_REF, STATIC_REF, DYNAMIC_REF = 2100.0, 3000.0, 1000.0  # r/min, N, N


class Bearing:
    """Recordings of one bearing in time order."""

    def __init__(self, name, arrays):
        self.name = name
        self.power500 = arrays["power500"]  # (K, 2, 64): g^2 in 500 Hz bands, sensors A and C
        self.speed = arrays["speed"]  # r/min
        self.static_load = arrays["static_load"]  # N
        self.dynamic_load = arrays["dynamic_load"]  # N
        self.temperature = arrays["temperature"]  # deg C
        self.measurement = arrays["measurement"]  # number of the recording in the original test

    def __len__(self):
        return len(self.speed)

    @property
    def conditions(self):
        """Logarithmic condition vector x_k = [ln n/n0, ln Fs/Fs0, ln Fd/Fd0]."""
        return np.c_[
            np.log(self.speed / SPEED_REF),
            np.log(self.static_load / STATIC_REF),
            np.log(np.maximum(self.dynamic_load, 50.0) / DYNAMIC_REF),
        ]

    def band_power(self, width_khz):
        """Power in bands of the given width, shape (K, 2, number of bands)."""
        k = int(round(width_khz * 2))
        return self.power500.reshape(len(self), 2, 64 // k, k).sum(axis=3)

    @property
    def level(self):
        """y_k = ln(RMS) of the sensors A and C, shape (K, 2)."""
        return 0.5 * np.log(self.band_power(2).sum(axis=2))


def load_paderborn(path=DATA_FILE):
    """Return {name: Bearing} for the 16 bearings."""
    file = np.load(path)
    keys = ("power500", "speed", "static_load", "dynamic_load", "temperature", "measurement")
    return {b: Bearing(b, {k: file[f"{b}_{k}"] for k in keys}) for b in BEARINGS}
