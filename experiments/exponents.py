"""Speed exponents of the healthy and the damaged stage, their course over life, and band-wise exponents (Sections 6.2, 6.3)."""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import RESULTS, SELECTION, load_paderborn

from aset.data import ONSET
from aset.exponents import bootstrap_change, detrended_windows, slope, stages

BANDS = ((0, 2), (2, 8), (8, 16), (16, 32))  # kHz
data = load_paderborn()
rng = np.random.default_rng(0)
rows, deciles, bands = [], [], []
for name in SELECTION + ["B12"]:
    b = data[name]
    x, n = b.conditions, len(b)
    healthy, damaged = stages(b, ONSET[name])
    for c, sensor in enumerate("AC"):
        power = b.band_power(2)[:, c]
        for signal, y in (("0-32 kHz", 0.5 * np.log(power.sum(axis=1))), ("4-32 kHz", 0.5 * np.log(power[:, 2:].sum(axis=1)))):
            h, d = detrended_windows(x, y, healthy), detrended_windows(x, y, damaged)
            low, high = bootstrap_change(h, d, rng)
            rows.append(
                dict(
                    bearing=name,
                    sensor=sensor,
                    signal=signal,
                    healthy=slope(h),
                    damaged=slope(d),
                    change=slope(d) - slope(h),
                    low=low,
                    high=high,
                    temperature_healthy=b.temperature[healthy].mean(),
                    temperature_damaged=b.temperature[damaged].mean(),
                )
            )
        y = 0.5 * np.log(power.sum(axis=1))
        for q in range(10):
            part = np.arange(int(q * n / 10), int((q + 1) * n / 10))
            deciles.append(dict(bearing=name, sensor=sensor, decile=q, exponent=slope(detrended_windows(x, y, part))))
        fine, total = b.power500[:, c], b.power500[:, c].sum(axis=1)
        for lo, hi in BANDS:
            p = fine[:, 2 * lo : 2 * hi].sum(axis=1)
            y = 0.5 * np.log(p)
            bands.append(
                dict(
                    bearing=name,
                    sensor=sensor,
                    band=f"{lo}-{hi}",
                    healthy=slope(detrended_windows(x, y, healthy)),
                    damaged=slope(detrended_windows(x, y, damaged)),
                    share_healthy=(p / total)[healthy].mean(),
                    share_damaged=(p / total)[damaged].mean(),
                    rise_db=10 * np.log10(p[damaged].mean() / p[healthy].mean()),
                )
            )
rows, bands = pd.DataFrame(rows), pd.DataFrame(bands)
rows.to_csv(RESULTS / "exponents.csv", index=False)
pd.DataFrame(deciles).to_csv(RESULTS / "exponents_over_life.csv", index=False)
bands.to_csv(RESULTS / "exponents_by_band.csv", index=False)

broad = rows[rows.signal == "0-32 kHz"]
for sensor, g in broad.groupby("sensor"):
    print(
        f"sensor {sensor}: median healthy {g.healthy.median():.2f}, damaged {g.damaged.median():.2f}, change {g.change.median():+.2f}, "
        f"positive in {(g.change > 0).sum()}/{len(g)}, Wilcoxon p = {wilcoxon(g.change).pvalue:.3f}"
    )
print(
    bands.groupby("band", sort=False)[["healthy", "damaged", "share_healthy", "share_damaged", "rise_db"]]
    .median()
    .round(2)
    .to_string()
)
