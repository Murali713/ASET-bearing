"""Error measures and statistical tests of the paper."""

import numpy as np
from scipy.stats import wilcoxon

from .method import limit_probability

LIMITS = (2, 3, 4, 5, 6)  # g


def life_window(p, start=0.8, stop=1.0):
    """Mask of the recordings with a forecast between the given fractions of life."""
    k = np.arange(len(p))
    return (k >= start * len(p)) & (k < stop * len(p) if stop < 1 else True) & ~np.isnan(p[:, 0])


def late_error(p, y):
    """Main metric: mean absolute error of ln(RMS) in the last 20% of life, Eq. (23)."""
    m = life_window(p)
    return np.abs(p[m] - y[m]).mean()


def accuracy(p, y):
    """All accuracy metrics of Table 9 for one bearing."""
    late, early, middle = life_window(p), life_window(p, 0.0, 0.3), life_window(p, 0.3, 0.8)
    e, t = p[late] - y[late], y[late]
    r2 = [1 - (e[:, c] ** 2).sum() / ((t[:, c] - t[:, c].mean()) ** 2).sum() for c in range(y.shape[1])]
    return dict(
        mae=np.abs(e).mean(),
        rmse=np.sqrt((e**2).mean()),
        mape=100 * np.abs(np.expm1(e)).mean(),
        r2=np.mean(r2),
        p95=np.quantile(np.abs(e), 0.95),
        early=np.abs(p[early] - y[early]).mean(),
        middle=np.abs(p[middle] - y[middle]).mean(),
    )


def detection_rate(score, event, false_alarms=0.05):
    """Share of the events with an alarm at a given false-alarm rate, by linear interpolation of the ROC curve."""
    thresholds = np.r_[np.inf, np.sort(np.unique(score))[::-1]]
    rate = [((score[~event] >= t).mean(), (score[event] >= t).mean()) for t in thresholds]
    x, y = np.array(rate).T
    i = np.searchsorted(x, false_alarms, side="right")  # first point beyond the false-alarm rate
    if i == len(x):
        return y[-1]
    return y[i - 1] + (y[i] - y[i - 1]) * (false_alarms - x[i - 1]) / (x[i] - x[i - 1])


def limit_scores(p, y, memory=100):
    """Brier score, missed exceedances and false alarms for every limit exceeded in 2-98% of the second half of life."""
    level, forecast = y.max(axis=1), p.max(axis=1)
    index = np.arange(len(y) // 2, len(y))
    rows = []
    for g in LIMITS:
        exceeded = level[index] > np.log(g)
        if not 0.02 < exceeded.mean() < 0.98:
            continue
        prob = limit_probability(level, forecast, g, index, memory)
        rows.append(
            dict(
                limit=g,
                brier=((prob - exceeded) ** 2).mean(),
                missed=(prob[exceeded] <= 0.5).mean(),
                false=(prob[~exceeded] > 0.5).mean(),
                detection=detection_rate(prob, exceeded),
            )
        )
    return rows


def residual_slope(p, y, x):
    """Slope of the signed error on the speed step in the last 20% of life, per sensor (NaN at constant speed)."""
    n = len(y)
    if x[:, 0].std() < 0.02:
        return np.full(y.shape[1], np.nan)
    k = np.arange(int(np.ceil(0.8 * n)), n)
    step = x[k, 0] - np.array([x[j - 10 : j, 0].mean() for j in k])
    return np.array([np.polyfit(step, y[k, c] - p[k, c], 1)[0] for c in range(y.shape[1])])


def holm(p_values):
    """Holm correction for multiple tests."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1.0)
    return out


def compare(table, reference="Proposed"):
    """Paired comparison over bearings (rows) of the reference method with every other column."""
    others = [c for c in table if c != reference]
    p = holm([wilcoxon(table[reference] - table[c]).pvalue for c in others])
    return {
        c: dict(
            mean=table[c].mean(),
            wins=int((table[reference] < table[c]).sum()),
            p=q,
            reduction=100 * (1 - table[reference].mean() / table[c].mean()),
        )
        for c, q in zip(others, p)
    }
