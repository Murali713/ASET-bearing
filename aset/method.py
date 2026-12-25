"""Proposed method: healthy law (M1), Kalman filter bank (M2), online weights (M3) and limit forecast (M4).

Every forecast of recording k + h uses the levels and conditions up to recording k and the condition of recording k + h.
Equation numbers refer to the paper.
"""

from dataclasses import dataclass, field
from itertools import product

import numpy as np

LEVEL_VARIANCES = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
EXPONENT_VARIANCES = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
DEFAULT_BANK = np.array(list(product(LEVEL_VARIANCES, EXPONENT_VARIANCES)))
START_FILTER = (3e-3, 3e-4)  # filter used until the first forecast error is available


@dataclass
class Settings:
    healthy: int = 60  # N_h, recordings of the healthy law
    ridge: float = 0.05  # rho
    min_variance: float = 4e-4  # V_min
    clip: float = 4.0  # kappa, innovation limit in standard deviations
    discount: float = 0.95  # lambda
    rate: float = 2.0  # eta
    bank: np.ndarray = field(default_factory=lambda: DEFAULT_BANK.copy())
    # Switches of the ablation study
    tracked: tuple = (1, 1, 1)  # speed, static-load and dynamic-load exponent states
    use_healthy_law: bool = True
    weighting: str = "exponential"  # "exponential", "equal" or "best"


def fit_healthy_law(x, y, ridge):
    """Ridge regression of the level on the conditions, Eq. (9). Returns [[beta_0], [beta]] per sensor."""
    z = np.c_[np.ones(len(x)), x]
    penalty = np.diag([0.0] + [ridge] * x.shape[1])
    return np.linalg.solve(z.T @ z + penalty, z.T @ y)


def initial_weights(bank):
    """All weight on START_FILTER if it is part of the bank, equal weights otherwise."""
    w = np.array([float(tuple(g) == START_FILTER) for g in bank])
    return w if w.any() else np.ones(len(bank))


def online_weights(loss, rate):
    """Exponential weights with the scale tau_k, Eq. (19). loss: (sensors, filters)."""
    best = loss.min(axis=1, keepdims=True)
    w = np.exp(-rate * (loss - best) / np.maximum(best / 20.0, 1e-3))
    return w / w.sum(axis=1, keepdims=True)


class ASET:
    """Adaptive speed-exponent tracking for the levels y (K, sensors) under the conditions x (K, 3)."""

    def __init__(self, settings=None):
        self.s = settings or Settings()

    def fit(self, x, y):
        """Run the filter bank over all recordings. The states at recording k depend on recordings 1..k only,
        except for the first N_h recordings, which define the healthy law."""
        s, n_h = self.s, self.s.healthy
        n, sensors, filters = len(x), y.shape[1], len(s.bank)
        if s.use_healthy_law:
            law = fit_healthy_law(x[:n_h], y[:n_h], s.ridge)
        else:
            law = np.vstack([y[:n_h].mean(axis=0), np.zeros((x.shape[1], sensors))])
        self.law = law
        self.healthy_level = np.c_[np.ones(n), x] @ law
        self.h = np.c_[np.ones(n), x - x[:n_h].mean(axis=0)]  # observation vectors h_k
        residual = y - self.healthy_level  # Eq. (10)
        noise = np.maximum(residual[:n_h].var(axis=0), s.min_variance)[:, None] * np.ones((1, filters))

        process = np.zeros((sensors, filters, 4, 4))  # Q_j
        cov = np.zeros((sensors, filters, 4, 4))  # P_j
        process[..., 0, 0] = s.bank[:, 0]
        cov[..., 0, 0] = 1.0
        prior = 50.0 if s.use_healthy_law else 200.0
        for i, on in enumerate(s.tracked, start=1):
            process[..., i, i] = s.bank[:, 1] * on
            cov[..., i, i] = prior * noise * on

        mean = np.zeros((sensors, filters, 4))
        self.states = np.zeros((n, sensors, filters, 4), dtype="f4")
        for k in range(n):
            h = self.h[k]
            cov = cov + process  # Eq. (12)
            ph = cov @ h
            var = ph @ h + noise
            innovation = residual[k][:, None] - mean @ h
            bound = s.clip * np.sqrt(var)
            innovation = np.clip(innovation, -bound, bound)  # Eq. (13)
            gain = ph / var[..., None]  # Eq. (14)
            mean = mean + gain * innovation[..., None]
            cov = cov - gain[..., None] * ph[..., None, :]
            self.states[k] = mean
        self.y = y
        return self

    def filter_forecasts(self, horizon=1):
        """Forecasts of every filter, Eq. (17), shape (K, sensors, filters); NaN before the first forecast."""
        n, sensors, filters = self.states.shape[:3]
        out = np.full((n, sensors, filters), np.nan)
        k = np.arange(self.s.healthy - 1 + horizon, n)
        out[k] = np.einsum("ka,kcja->kcj", self.h[k], self.states[k - horizon]) + self.healthy_level[k][:, :, None]
        return out

    def forecast(self, horizon=1):
        """Combined forecast, Eqs. (18)-(20). Also stores the weights available for each recording."""
        s = self.s
        single = self.filter_forecasts(horizon)
        n, sensors, filters = single.shape
        out = np.full((n, sensors), np.nan)
        self.weights = np.full((n, sensors, filters), np.nan)
        start = initial_weights(s.bank)
        loss = np.zeros((sensors, filters))
        history = {}
        for k in range(s.healthy - 1 + horizon, n):
            past = history.get(k - horizon)  # losses known at the forecast origin
            if past is None:
                w = np.tile(start / start.sum(), (sensors, 1))
            elif s.weighting == "equal":
                w = np.full((sensors, filters), 1.0 / filters)
            elif s.weighting == "best":
                w = (past == past.min(axis=1, keepdims=True)).astype(float)
                w /= w.sum(axis=1, keepdims=True)
            else:
                w = online_weights(past, s.rate)
            self.weights[k] = w
            out[k] = (w * single[k]).sum(axis=1)
            loss = s.discount * loss + np.abs(single[k] - self.y[k][:, None])
            history[k] = loss.copy()
        return out

    def speed_exponent(self):
        """Tracked speed exponent q_k per sensor (call after forecast)."""
        return self.law[1] + (self.weights * self.states[..., 1]).sum(axis=2)


def limit_probability(level, forecast, limit, index, memory=100, first=61):
    """Probability that the level of recording k exceeds the limit (in g), Eq. (22), for k in index.

    level and forecast: larger value of the sensors. Only forecast errors before recording k are used."""
    error = level - forecast
    out = np.empty(len(index))
    for i, k in enumerate(index):
        past = error[max(first, k - memory) : k]
        out[i] = (np.sum(forecast[k] + past > np.log(limit)) + 0.5) / (len(past) + 1)
    return out
