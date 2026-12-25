"""Ablation of the components and sensitivity to the design settings (Sections 6.10, 6.11)."""

from itertools import product


import numpy as np
import pandas as pd

from common import BEARINGS, RESULTS, late_error, load_paderborn

from aset.evaluation import compare, limit_scores, residual_slope
from aset.method import ASET, DEFAULT_BANK, LEVEL_VARIANCES, Settings

LEVEL_ONLY = np.array([(v, 0.0) for v in LEVEL_VARIANCES])
VARIANTS = {
    "Full method (Proposed)": {},
    "Without exponent states": dict(bank=LEVEL_ONLY, tracked=(0, 0, 0)),
    "Without speed-exponent state": dict(tracked=(0, 1, 1)),
    "Without load-exponent states": dict(tracked=(1, 0, 0)),
    "Constant exponents": dict(bank=LEVEL_ONLY),
    "Constant level": dict(bank=np.array([(0.0, v) for v in sorted(set(DEFAULT_BANK[:, 1]))])),
    "Without healthy law": dict(use_healthy_law=False),
    "Single filter": dict(bank=np.array([[3e-3, 1e-3]])),
    "Equal weights": dict(weighting="equal"),
    "Best filter only": dict(weighting="best"),
    "Without discount": dict(discount=1.0),
    "Without innovation clipping": dict(clip=1e9),
    "Without zero-variance filters": dict(bank=DEFAULT_BANK[DEFAULT_BANK[:, 1] > 0]),
}


def grid(levels, exponents):
    return np.array(list(product(levels, exponents)))


SWEEPS = {
    "filters": {
        4: dict(bank=grid((1e-3, 1e-2), (0, 3e-3))),
        9: dict(bank=grid((3e-4, 3e-3, 3e-2), (0, 1e-3, 1e-2))),
        15: dict(bank=grid((3e-4, 3e-3, 3e-2), (0, 3e-4, 1e-3, 3e-3, 3e-2))),
        35: {},
        90: dict(bank=grid(np.geomspace(1e-4, 1e-1, 9), np.r_[0, np.geomspace(3e-5, 1e-1, 9)])),
    },
    "healthy recordings": {v: dict(healthy=v) for v in (30, 45, 60, 90, 120)},
    "clipping": {v: dict(clip=v) for v in (2.0, 3.0, 4.0, 6.0, 1e9)},
    "discount and rate": {f"{a}|{r}": dict(discount=a, rate=r) for a in (0.9, 0.95, 0.98, 1.0) for r in (0.5, 1.0, 2.0, 4.0)},
}

data = load_paderborn()
rows, sweeps, level_only = [], [], {}
for b in BEARINGS:
    x, y = data[b].conditions, data[b].level
    for name, change in VARIANTS.items():
        model = ASET(Settings(**change)).fit(x, y)
        p, far = model.forecast(1), model.forecast(20)
        m = np.arange(len(y)) >= 0.8 * len(y)
        scores = limit_scores(p, y)
        slopes = residual_slope(p, y, x)
        rows.append(
            dict(
                bearing=b,
                variant=name,
                mae=late_error(p, y),
                rmse=np.sqrt(((p[m] - y[m]) ** 2).mean()),
                mae20=late_error(far, y),
                brier=np.mean([s["brier"] for s in scores]) if scores else np.nan,
                slope=np.abs(slopes).mean(),
            )
        )
        if name == "Full method (Proposed)":
            for memory in (25, 50, 100, 200, 400):
                s = limit_scores(p, y, memory)
                sweeps.append(
                    dict(
                        bearing=b,
                        setting="error memory (Brier)",
                        value=memory,
                        mae=np.mean([r["brier"] for r in s]) if s else np.nan,
                    )
                )
        if name == "Without exponent states":
            level_only[b] = p
    for setting, values in SWEEPS.items():
        for value, change in values.items():
            sweeps.append(
                dict(bearing=b, setting=setting, value=value, mae=late_error(ASET(Settings(**change)).fit(x, y).forecast(1), y))
            )
    print(b, "done", flush=True)
rows, sweeps = pd.DataFrame(rows), pd.DataFrame(sweeps)
rows.to_csv(RESULTS / "ablation.csv", index=False)
sweeps.to_csv(RESULTS / "sweeps.csv", index=False)
np.savez_compressed(RESULTS / "forecasts_frozen_exponents.npz", **level_only)
print(rows.groupby("variant")[["mae", "rmse", "mae20", "brier", "slope"]].mean().loc[list(VARIANTS)].round(4).to_string())
table = rows.pivot(index="bearing", columns="variant", values="mae")
print(pd.DataFrame(compare(table, "Full method (Proposed)")).T.round(4).to_string())
