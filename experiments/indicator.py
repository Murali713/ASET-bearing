"""Health indicator at the reference condition: scatter, residual slope on the speed, trend and time of the first alarm (Section 6.9).

The indicator of recording k is y_k - [f_k(x_k) - f_k(x_ref)]. f_k is the relation between level and condition that a method
has estimated from the recordings before k, and x_ref is the mean condition of the healthy recordings."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import BEARINGS, RESULTS, load_paderborn

from aset import baselines as bl
from aset.evaluation import compare
from aset.method import ASET

data = load_paderborn()
x = {b: data[b].conditions for b in BEARINGS}
y = {b: data[b].level for b in BEARINGS}
HEALTHY = 60


def at_reference(forecast):
    """Difference between the forecasts at the measured and at the reference condition for a method forecast(x_query)."""
    return lambda b: y[b] - (forecast(b, x[b]) - forecast(b, np.tile(x[b][:HEALTHY].mean(axis=0), (len(x[b]), 1))))


def aset_forecast(b, query):
    model = ASET().fit(x[b], y[b])
    model.forecast(1)
    law = np.c_[np.ones(len(query)), query] @ model.law
    h = np.c_[np.ones(len(query)), query - x[b][:HEALTHY].mean(axis=0)]
    out = np.full(y[b].shape, np.nan)
    k = np.arange(HEALTHY, len(query))
    out[k] = np.einsum("kcj,ka,kcja->kc", model.weights[k], h[k], model.states[k - 1]) + law[k]
    return out


def least_squares(b, query, factor):
    """One-step forecast of recursive least squares at an arbitrary condition."""
    law = bl.fit_healthy_law(x[b][:HEALTHY], y[b][:HEALTHY], bl.RIDGE)
    center = x[b][:HEALTHY].mean(axis=0)
    h, g = np.c_[np.ones(len(query)), x[b] - center], np.c_[np.ones(len(query)), query - center]
    ridge = np.diag([0.0] + [bl.RIDGE] * 3)
    start = np.r_[y[b][:HEALTHY].mean(axis=0)[None], law[1:]]
    a, c, out = np.diag([1e-2] + [bl.RIDGE] * 3), np.zeros((4, 2)), np.full(y[b].shape, np.nan)
    for k in range(len(query)):
        if k >= HEALTHY:
            out[k] = g[k] @ np.linalg.solve(a + ridge, c + ridge @ start)
        a, c = factor * a + np.outer(h[k], h[k]), factor * c + np.outer(h[k], y[b][k])
    return out


def bank_indicator(b, setting):
    """Weights from the forecast errors at the measured conditions, applied to the indicators of all members."""
    reference = np.tile(x[b][:HEALTHY].mean(axis=0), (len(x[b]), 1))
    single = np.stack([least_squares(b, x[b], f) for f in bl.FORGETTING_BANK], axis=-1)
    normal = np.stack([least_squares(b, reference, f) for f in bl.FORGETTING_BANK], axis=-1)
    loss, out = np.zeros(single.shape[1:]), np.full(y[b].shape, np.nan)
    for k in range(HEALTHY, len(out)):
        w = bl.online_weights(loss, setting[1])
        out[k] = y[b][k] - (w * (single[k] - normal[k])).sum(axis=1)
        loss = setting[0] * loss + np.abs(single[k] - y[b][k][:, None])
    return out


def moving_forecast(b, query, window):
    out = np.full(y[b].shape, np.nan)
    for k in range(HEALTHY, len(query)):
        u, v = x[b][k - window : k], y[b][k - window : k]
        c = u - u.mean(axis=0)
        out[k] = v.mean(axis=0) + (query[k] - u.mean(axis=0)) @ np.linalg.solve(c.T @ c + 0.02 * np.eye(3), c.T @ (v - v.mean(axis=0)))
    return out


# settings of the compared methods: those selected for the next-recording forecast
chosen = pd.read_csv(RESULTS / "selected_settings.csv").query("horizon == 1").set_index(["method", "bearing"]).setting
INDICATORS = {
    "Proposed": at_reference(aset_forecast),
    "Least-squares bank": lambda b: bank_indicator(b, eval(chosen["Least-squares bank", b])),
    "Recursive least squares": lambda b: at_reference(lambda c, q: least_squares(c, q, float(chosen["Recursive least squares", b])))(b),
    "Moving regression": lambda b: at_reference(lambda c, q: moving_forecast(c, q, int(chosen["Moving regression", b])))(b),
    "Fixed correction": lambda b: y[b] - bl.linear_correction(x[b], y[b]),
    "Quadratic law": lambda b: y[b] - bl.quadratic_correction(x[b], y[b]),
    "No correction": lambda b: y[b],
}


def scores(z, b):
    n, out = len(z), []
    late = np.arange(int(np.ceil(0.8 * n)), n)
    for c in range(2):
        s = pd.Series(z[HEALTHY:, c], index=np.arange(HEALTHY, n))
        deviation = (s - s.rolling(21, center=True, min_periods=5).median()).loc[late].to_numpy()
        u = x[b][late, 0] - pd.Series(x[b][:, 0]).rolling(21, center=True, min_periods=5).mean()[late].to_numpy()
        slope = np.polyfit(u, deviation, 1)[0] if x[b][:, 0].std() > 0.02 else np.nan
        # alarm: median of five recordings above the largest value of the first 20 % of life in three consecutive recordings
        m = s.rolling(5, min_periods=5).median().to_numpy()
        start = int(0.2 * n) - HEALTHY if 0.2 * n > HEALTHY + 20 else 20
        above = m[start:] > np.nanmax(m[:start])
        run = np.where(above[2:] & above[1:-1] & above[:-2])[0]
        alarm = 100 * (run[0] + 2 + start + HEALTHY) / n if len(run) else 100.0
        out.append((deviation.std(), abs(slope), spearmanr(s.index, s).statistic, alarm))
    return dict(zip(("scatter", "slope", "trend", "alarm"), np.mean(out, axis=0)))


rows = [dict(method=m, bearing=b, **scores(f(b), b)) for m, f in INDICATORS.items() for b in BEARINGS]
rows = pd.DataFrame(rows)
rows.to_csv(RESULTS / "indicator.csv", index=False)
print(rows.groupby("method", sort=False)[["scatter", "slope", "trend", "alarm"]].mean().round(3).to_string())
for column in ("scatter", "trend", "alarm"):
    print(column, pd.DataFrame(compare(rows.pivot(index="bearing", columns="method", values=column))).T.round(4).to_string())
