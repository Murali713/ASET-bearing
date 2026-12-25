"""Compared forecasting methods that need no other bearings.

All functions return forecasts of shape (K, sensors) for recording k made at recording k - horizon.
x: logarithmic conditions (K, 3); y: levels ln(RMS) (K, sensors)."""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel
from sklearn.neural_network import MLPRegressor

from .method import fit_healthy_law, online_weights

HEALTHY, RIDGE = 60, 0.05
FORGETTING_BANK = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 1.0)
WEIGHTING = [(d, r) for d in (0.9, 0.95, 0.98, 1.0) for r in (0.5, 1.0, 2.0, 4.0)]  # discount and rate of the weights
BASE_WINDOW = 5  # window of the fixed correction that serves as the starting point of the learned models


def track_level(y, correction, horizon, window):
    """Mean of the last recordings after removal of a fixed correction, evaluated at the new condition."""
    out = np.full(y.shape, np.nan)
    residual = y - correction
    for k in range(HEALTHY - 1 + horizon, len(y)):
        out[k] = residual[k - horizon + 1 - window : k - horizon + 1].mean(axis=0) + correction[k]
    return out


# Fixed corrections -----------------------------------------------------------------------------------------------
def linear_correction(x, y):
    """Linear law of the healthy recordings (same law as in the proposed method)."""
    return x @ fit_healthy_law(x[:HEALTHY], y[:HEALTHY], RIDGE)[1:]


def quadratic_correction(x, y):
    """Quadratic law of the healthy recordings, limited to the healthy range of the regressors."""
    f = np.c_[x, x**2]
    z = (f - f[:HEALTHY].mean(axis=0)) / (f[:HEALTHY].std(axis=0) + 1e-6)
    h = z[:HEALTHY]
    b = np.linalg.solve(h.T @ h + np.eye(f.shape[1]), h.T @ (y[:HEALTHY] - y[:HEALTHY].mean(axis=0)))
    return np.clip(z, h.min(axis=0), h.max(axis=0)) @ b


def _standardize(x, y):
    mean, sd = x[:HEALTHY].mean(axis=0), x[:HEALTHY].std(axis=0) + 0.02
    level, scale = y[:HEALTHY].mean(axis=0), y[:HEALTHY].std(axis=0) + 1e-6
    return np.clip((x - mean) / sd, -3, 3), (y[:HEALTHY] - level) / scale, level, scale


def gaussian_process_correction(x, y):
    """Gaussian process with a linear and a squared-exponential kernel fitted on the healthy recordings."""
    z, target, level, scale = _standardize(x, y)
    out = np.zeros_like(y)
    for c in range(y.shape[1]):
        kernel = ConstantKernel(1.0) * DotProduct(1.0) + ConstantKernel(0.3) * RBF([1.0] * 3, (0.3, 30)) + WhiteKernel(0.2)
        model = GaussianProcessRegressor(kernel, random_state=0).fit(z[:HEALTHY], target[:, c])
        out[:, c] = model.predict(z) * scale[c] + level[c]
    return out


def neural_correction(x, y, alpha, members=5):
    """Mean of small neural networks fitted on the healthy recordings."""
    z, target, level, scale = _standardize(x, y)
    out = np.zeros_like(y)
    for c in range(y.shape[1]):
        nets = [
            MLPRegressor(
                hidden_layer_sizes=(16, 16), activation="tanh", solver="lbfgs", alpha=alpha, max_iter=400, random_state=r
            )
            .fit(z[:HEALTHY], target[:, c])
            .predict(z)
            for r in range(members)
        ]
        out[:, c] = np.mean(nets, axis=0) * scale[c] + level[c]
    return out


# Forecasting methods ---------------------------------------------------------------------------------------------
def no_correction(x, y, horizon, window):
    return track_level(y, np.zeros_like(y), horizon, window)


def fixed_correction(x, y, horizon, window=BASE_WINDOW):
    return track_level(y, linear_correction(x, y), horizon, window)


def band_line(x, power, horizon, window):
    """Linear healthy law in each of 16 bands of 2 kHz. power: (K, sensors, bands)."""
    n, sensors, bands = power.shape
    logp = np.log(power.reshape(n, -1))
    correction = linear_correction(x, logp)
    residual = logp - correction
    out = np.full((n, sensors), np.nan)
    for k in range(HEALTHY - 1 + horizon, n):
        past = np.arange(k - horizon + 1 - window, k - horizon + 1)
        p = np.exp(residual[past] + correction[k]).reshape(window, sensors, bands)
        out[k] = (0.5 * np.log(p.sum(axis=2))).mean(axis=0)
    return out


def moving_regression(x, y, horizon, window):
    """Regression of the level on the conditions in a sliding window."""
    out = np.full(y.shape, np.nan)
    for k in range(HEALTHY - 1 + horizon, len(y)):
        past = np.arange(max(0, k - horizon + 1 - window), k - horizon + 1)
        center = x[past].mean(axis=0)
        c = x[past] - center
        slope = np.linalg.solve(c.T @ c + 0.02 * np.eye(x.shape[1]), c.T @ (y[past] - y[past].mean(axis=0)))
        out[k] = y[past].mean(axis=0) + (x[k] - center) @ slope
    return out


def recursive_least_squares(x, y, horizon, forgetting):
    """Recursive least squares with exponential forgetting, regularized toward the healthy law."""
    law = fit_healthy_law(x[:HEALTHY], y[:HEALTHY], RIDGE)
    h = np.c_[np.ones(len(x)), x - x[:HEALTHY].mean(axis=0)]
    ridge = np.diag([0.0] + [RIDGE] * x.shape[1])
    start = np.r_[y[:HEALTHY].mean(axis=0)[None], law[1:]]
    a, b = np.diag([1e-2] + [RIDGE] * x.shape[1]), np.zeros((h.shape[1], y.shape[1]))
    theta = np.zeros((len(x), h.shape[1], y.shape[1]))
    for k in range(len(x)):
        a = forgetting * a + np.outer(h[k], h[k])
        b = forgetting * b + np.outer(h[k], y[k])
        theta[k] = np.linalg.solve(a + ridge, b + ridge @ start)
    out = np.full(y.shape, np.nan)
    k = np.arange(HEALTHY - 1 + horizon, len(x))
    out[k] = np.einsum("ka,kac->kc", h[k], theta[k - horizon])
    return out


def combine(single, y, horizon, discount, rate):
    """Online weighting of several forecasts (K, sensors, J) with the weights of the proposed method, Eqs. (18)-(20)."""
    n, sensors, members = single.shape
    out, loss, history = np.full((n, sensors), np.nan), np.zeros((sensors, members)), {}
    for k in range(HEALTHY - 1 + horizon, n):
        past = history.get(k - horizon)
        w = np.full((sensors, members), 1.0 / members) if past is None else online_weights(past, rate)
        out[k] = (w * single[k]).sum(axis=1)
        loss = discount * loss + np.abs(single[k] - y[k][:, None])
        history[k] = loss.copy()
    return out


def least_squares_bank(x, y, horizon):
    """Recursive least squares with every forgetting factor of FORGETTING_BANK, shape (K, sensors, J)."""
    return np.stack([recursive_least_squares(x, y, horizon, f) for f in FORGETTING_BANK], axis=-1)
