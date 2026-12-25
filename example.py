"""Minimal example: forecast the vibration level of one bearing at the next speed and load."""

import numpy as np

from aset.baselines import fixed_correction
from aset.data import load_paderborn
from aset.evaluation import late_error
from aset.method import ASET, limit_probability

bearing = load_paderborn()["B08"]
x, y = bearing.conditions, bearing.level  # ln(speed, static load, dynamic load) and ln(RMS) of the two sensors

model = ASET().fit(x, y)
forecast = model.forecast(horizon=1)  # forecast[k] uses the recordings up to k - 1 and the condition of recording k
exponent = model.speed_exponent()
probability = limit_probability(y.max(axis=1), forecast.max(axis=1), limit=5.0, index=np.arange(len(y) - 5, len(y)))

print("speed exponent of sensor A: healthy %.2f, last recording %.2f" % (model.law[1, 0], exponent[-1, 0]))
print(
    "error in the last 20%% of life: proposed %.3f, fixed correction %.3f"
    % (late_error(forecast, y), late_error(fixed_correction(x, y, 1), y))
)
print("probability of more than 5 g in the last five recordings:", probability.round(2))
