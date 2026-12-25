"""Contribution of power transfer between bands and of exponent changes inside bands to the change of the broadband exponent.

The broadband exponent is the power-weighted mean of the band exponents, q = sum_i pi_i q_i. Its change between the healthy and
the damaged stage is split into sum_i (change of pi_i) * (mean q_i) and sum_i (mean pi_i) * (change of q_i) (Section 6.2)."""

import numpy as np
import pandas as pd

from common import RESULTS, VARYING_SPEED, load_paderborn

from aset.data import ONSET
from aset.exponents import detrended_windows, slope, stages

data = load_paderborn()
rows = []
for name in VARYING_SPEED:
    b = data[name]
    x = b.conditions
    parts = stages(b, ONSET[name])
    for c, sensor in enumerate("AC"):
        total = b.power500[:, c].sum(axis=1)
        broad = [slope(detrended_windows(x, 0.5 * np.log(total), i)) for i in parts]
        for width in (0.5, 1, 2):
            power = b.band_power(width)[:, c]
            # exponents and power shares of all bands in the healthy (0) and the damaged (1) stage
            q = np.array([[slope(detrended_windows(x, 0.5 * np.log(p), i)) for p in power.T] for i in parts])
            share = np.array([(power[i] / total[i, None]).mean(axis=0) for i in parts])
            transfer = ((share[1] - share[0]) * q.mean(axis=0)).sum()
            inside = (share.mean(axis=0) * (q[1] - q[0])).sum()
            rows.append(
                dict(bearing=name, sensor=sensor, width_khz=width, change=broad[1] - broad[0], transfer=transfer, inside=inside)
            )
rows = pd.DataFrame(rows)
rows.to_csv(RESULTS / "decomposition.csv", index=False)
print(rows[rows.width_khz == 0.5].round(2).to_string())
print(rows.groupby(["width_khz", "sensor"])[["change", "transfer", "inside"]].agg(["mean", "median"]).round(3).to_string())
