"""Retrospective measurement of the speed exponent within windows of ten recordings."""

import numpy as np

WINDOW = 10


def detrended_windows(x, y, index):
    """Remove mean and linear trend from conditions and level in each window of ten recordings."""
    block, out = index // WINDOW, []
    for g in np.unique(block):
        i = index[block == g]
        if len(i) < 5:
            continue
        t = (np.arange(len(i)) - (len(i) - 1) / 2) / len(i)
        trend = np.c_[np.ones(len(i)), t]

        def rest(v):
            return v - trend @ np.linalg.lstsq(trend, v, rcond=None)[0]

        out.append((rest(x[i]), rest(y[i])))
    return out


def slope(windows):
    """Speed exponent: coefficient of ln n in the pooled regression with the loads as covariates."""
    a = np.vstack([p for p, _ in windows])
    b = np.concatenate([q for _, q in windows])
    return np.linalg.lstsq(a, b, rcond=None)[0][0]


def stages(bearing, onset):
    """Healthy stage: first 20% of life, ended earlier at the published onset. Damaged stage: last 10%."""
    n = len(bearing)
    end = min(int(0.2 * n), np.searchsorted(bearing.measurement, onset))
    return np.arange(end), np.arange(int(0.9 * n), n)


def bootstrap_change(healthy, damaged, rng, samples=2000):
    """95% interval of the exponent change from resampled windows."""
    d = [
        slope([damaged[k] for k in rng.integers(0, len(damaged), len(damaged))])
        - slope([healthy[k] for k in rng.integers(0, len(healthy), len(healthy))])
        for _ in range(samples)
    ]
    return np.percentile(d, [2.5, 97.5])
