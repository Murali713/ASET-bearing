"""Unit tests of the proposed method on simulated data. Run: python -m pytest"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aset.baselines import combine, fixed_correction, least_squares_bank, moving_regression, recursive_least_squares
from aset.evaluation import detection_rate, holm
from aset.method import ASET, limit_probability


def simulate(n=800, final_exponent=2.5, seed=0):
    """Level with a speed exponent that rises from 1 to final_exponent in the second half of the record."""
    rng = np.random.default_rng(seed)
    x = np.c_[rng.uniform(-0.4, 0.4, n), rng.uniform(-0.3, 0.3, n), rng.uniform(-0.3, 0.3, n)]
    q = np.interp(np.arange(n), [0, n // 2, n], [1.0, 1.0, final_exponent])
    level = np.interp(np.arange(n), [0, n // 2, n], [0.0, 0.0, 1.5])
    y = (level + q * x[:, 0] + 0.3 * x[:, 1])[:, None] + rng.normal(0, 0.05, (n, 2))
    return x, y, q


def test_exponent_is_tracked():
    x, y, q = simulate()
    model = ASET().fit(x, y)
    model.forecast(1)
    assert np.abs(model.speed_exponent()[-100:] - q[-100:, None]).mean() < 0.2


def test_lower_error_than_fixed_correction():
    x, y, _ = simulate()
    late = slice(-160, None)
    proposed = np.abs(ASET().fit(x, y).forecast(1)[late] - y[late]).mean()
    fixed = np.abs(fixed_correction(x, y, 1)[late] - y[late]).mean()
    assert proposed < 0.6 * fixed


def test_no_method_uses_future_recordings():
    """Changing all levels after recording k must not change a forecast made at or before k."""
    x, y, _ = simulate()
    changed, k = y.copy(), 500
    changed[k + 1 :] += 5.0
    methods = {
        "proposed": lambda v, h: ASET().fit(x, v).forecast(h),
        "fixed": lambda v, h: fixed_correction(x, v, h),
        "regression": lambda v, h: moving_regression(x, v, h, 20),
        "rls": lambda v, h: recursive_least_squares(x, v, h, 0.95),
        "bank": lambda v, h: combine(least_squares_bank(x, v, h), v, h, 0.95, 2.0),
    }
    for name, forecast in methods.items():
        for h in (1, 20):
            a, b = forecast(y, h)[: k + h + 1], forecast(changed, h)[: k + h + 1]
            assert np.allclose(a, b, equal_nan=True), name


def test_limit_probability_uses_past_errors_only():
    x, y, _ = simulate()
    p = ASET().fit(x, y).forecast(1).max(axis=1)
    level = y.max(axis=1)
    changed = level.copy()
    changed[600:] += 3
    index = np.arange(500, 601)
    assert np.allclose(limit_probability(level, p, 2.0, index), limit_probability(changed, p, 2.0, index))


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_loss_bound():
    """Theorem 1: the discounted loss of the combined forecast stays below the bound at every recording."""
    x, y, _ = simulate()
    model = ASET().fit(x, y)
    combined, single, s = model.forecast(1), model.filter_forecasts(1), model.s
    loss, losses, scale, excess = np.zeros(2), np.zeros((2, 35)), np.full(2, 1e-3), np.zeros(2)
    for k in range(s.healthy, len(y)):
        error = np.abs(single[k] - y[k][:, None])
        c = s.rate / (s.discount * scale)
        loss = s.discount * loss + np.abs(combined[k] - y[k])
        losses = s.discount * losses + error
        excess = s.discount * excess + c * np.ptp(error, axis=1) ** 2 / 8
        scale = np.maximum(losses.min(axis=1) / 20, 1e-3)
        if k >= s.healthy + 5:
            assert (loss <= losses.min(axis=1) + scale * np.log(35) / s.rate + excess).all()


def test_detection_rate():
    event = np.repeat([False, True], 100)
    assert np.isclose(detection_rate(np.r_[np.zeros(100), np.ones(100)], event), 1.0)
    assert np.isclose(detection_rate(np.full(200, 0.5), event), 0.05)
