"""Effect of input noise, level noise and thinning on the proposed method and the fixed correction (Section 6.10)."""

import numpy as np
import pandas as pd

from common import BEARINGS, RESULTS, load_paderborn

from aset.baselines import fixed_correction
from aset.method import ASET

data = load_paderborn()
rows = []


def add(b, kind, value, x, y, truth):
    late = np.arange(len(truth)) >= 0.8 * len(truth)
    for name, p in (("Proposed", ASET().fit(x, y).forecast(1)), ("Fixed correction", fixed_correction(x, y, 1))):
        rows.append(dict(bearing=b, kind=kind, value=value, method=name, mae=np.nanmean(np.abs(p[late] - truth[late]))))


for b in BEARINGS:
    x, y = data[b].conditions, data[b].level
    rng = np.random.default_rng(int(b[1:]))
    for e in (0.01, 0.02, 0.05, 0.1):
        add(b, "input", e, x + np.log(np.maximum(1 + e * rng.standard_normal(x.shape), 0.2)), y, y)
    for e in (0.05, 0.1, 0.2):
        add(b, "level", e, x, y + e * rng.standard_normal(y.shape), y)
    for d in (2, 3, 4):
        add(b, "thinning", d, x[::d], y[::d], y[::d])
rows = pd.DataFrame(rows)
rows.to_csv(RESULTS / "robustness.csv", index=False)
print(rows.pivot_table(index=["kind", "value"], columns="method", values="mae").round(4).to_string())
