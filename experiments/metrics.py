"""Accuracy metrics, limit forecasts, ranks and tests of all methods (Sections 6.6, 6.8)."""

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range

from common import BEARINGS, METHODS, RESULTS, load_forecasts, load_paderborn

from aset.evaluation import accuracy, compare, limit_scores

data = load_paderborn()
y = {b: data[b].level for b in BEARINGS}
forecasts = load_forecasts()
rows, limits = [], []
for m in METHODS:
    for b in BEARINGS:
        p = forecasts[1, m, b]
        rows.append(dict(method=m, bearing=b, **accuracy(p, y[b])))
        limits += [dict(method=m, bearing=b, **r) for r in limit_scores(p, y[b])]
rows, limits = pd.DataFrame(rows), pd.DataFrame(limits)
rows.to_csv(RESULTS / "metrics.csv", index=False)
limits.to_csv(RESULTS / "limits.csv", index=False)
mae = rows.pivot(index="bearing", columns="method", values="mae")
ranks = mae.rank(axis=1).mean().sort_values()
k, n = mae.shape[1], len(mae)
critical = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
ranks.rename("rank").to_frame().assign(critical_difference=critical).to_csv(RESULTS / "ranks.csv")
print(rows.groupby("method")[["mae", "rmse", "mape", "r2", "p95", "early", "middle"]].mean().loc[METHODS].round(4).to_string())
print(pd.DataFrame(compare(mae)).T.round(5).to_string())
print("Friedman", friedmanchisquare(*[mae[c] for c in mae]), "critical difference", round(critical, 2))
