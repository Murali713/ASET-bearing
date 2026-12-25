"""UNSW run-to-failure tests: reading, stages of four speeds, exponents and forecasts."""

import re

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, hilbert, sosfiltfilt, welch

from .baselines import WEIGHTING
from .data import ROOT
from .method import DEFAULT_BANK, Settings, initial_weights, online_weights

RAW = ROOT / "data" / "unsw"  # raw files: data/unsw/Test1 ... Test4/vib_<cycles>_<Hz>.mat
LEVELS = ROOT / "data" / "unsw_levels.csv"  # RMS levels of all recordings, supplied with the code
G_PER_V = 100.0 / 9.80665  # accelerometer sensitivity 10 mV per m/s^2
FS = 51200
SETTINGS = Settings()


def read(path, channel):
    """Acceleration in g without its mean, channel "H" or "V"."""
    x = np.ravel(loadmat(path, variable_names=["acc" + channel])["acc" + channel]).astype(float) * G_PER_V
    return x - x.mean()


def raw_files(test=None, hz=None):
    """List of (test, cycles, Hz, path) in time order."""
    out = []
    for path in sorted(RAW.glob("Test*/vib_*.mat")):
        cycles, speed = map(int, re.match(r"vib_(\d+)_(\d+)", path.stem).groups())
        out.append((path.parent.name, cycles, speed, path))
    return sorted(r for r in out if test in (None, r[0]) and hz in (None, r[2]))


def raw_levels():
    """RMS levels computed from the raw files (the content of data/unsw_levels.csv)."""
    rows = [dict(test=t, cycles=c, hz=hz, H_rms=read(p, "H").std(), V_rms=read(p, "V").std()) for t, c, hz, p in raw_files()]
    return pd.DataFrame(rows).sort_values(["test", "cycles"]).reset_index(drop=True)


def stages(test_table):
    """Consecutive recordings form one stage until a speed repeats; a stage needs all four speeds."""
    out, current = [], []
    for _, r in test_table.iterrows():
        if any(c.hz == r.hz for c in current):
            out.append(current)
            current = []
        current.append(r)
    out.append(current)
    return [pd.DataFrame(s) for s in out if len(s) == 4]


def stage_exponents(stage_list, column):
    """Exponent of every stage and the pooled residual variance of the fits."""
    q, sse = [], 0.0
    for s in stage_list:
        x, y = np.log(s.hz), np.log(s[column])
        fit = np.polyfit(x, y, 1)
        q.append(fit[0])
        sse += ((y - np.polyval(fit, x)) ** 2).sum()
    return np.array(q), sse / (2 * len(stage_list)), ((x - x.mean()) ** 2).sum()


# Candidate settings of the compared methods: number of past recordings or forgetting factor
CANDIDATES = {
    "Fixed correction": (1, 2, 3, 4, 6, 8),
    "No correction": (1, 2, 3, 4, 6, 8),
    "Moving regression": (3, 4, 5, 6, 8, 12),
    "Recursive least squares": (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    "Least-squares bank": WEIGHTING,
}


def compared_forecast(method, setting, x, y, healthy=4):
    """Next-recording forecast of a compared method. x: ln(n/12 Hz), y: ln(RMS); healthy law from the first stage."""
    if method == "Least-squares bank":
        factors = CANDIDATES["Recursive least squares"]
        members = np.array([compared_forecast("Recursive least squares", f, x, y, healthy) for f in factors]).T
        out, loss = np.full(len(y), np.nan), np.zeros(len(factors))
        for k in range(healthy, len(y)):
            out[k] = online_weights(loss[None], setting[1])[0] @ members[k]
            loss = setting[0] * loss + np.abs(members[k] - y[k])
        return out
    q0, b0 = np.polyfit(x[:healthy], y[:healthy], 1)
    law = b0 + q0 * x
    out = np.full(len(y), np.nan)
    a = np.eye(2) * 0.05
    b = a @ np.array([b0, q0])
    for k in range(len(y)):
        g = np.r_[1.0, x[k]]
        if k >= healthy:
            if method == "Recursive least squares":
                out[k] = g @ np.linalg.solve(a, b)
            else:
                past = np.arange(max(0, k - setting), k)
                if method == "Fixed correction":
                    out[k] = (y - law)[past].mean() + law[k]
                elif method == "No correction":
                    out[k] = y[past].mean()
                else:
                    out[k] = np.polyval(np.polyfit(x[past], y[past], 1), x[k])
        if method == "Recursive least squares":
            a = setting * a + np.outer(g, g)
            b = setting * b + g * y[k]
    return out


def proposed_forecasts(x, y, healthy=4):
    """Proposed method with unchanged settings, and its variants with constant and with frozen exponents."""
    s, n = SETTINGS, len(y)
    q0, b0 = np.polyfit(x[:healthy], y[:healthy], 1)
    law = b0 + q0 * x
    r = y - law
    h = np.c_[np.ones(n), x - x[:healthy].mean()]
    noise = max(r[:healthy].var(), s.min_variance)

    def bank(filters, tracked, start):
        mean, cov = np.zeros((len(filters), 2)), np.zeros((len(filters), 2, 2))
        cov[:, 0, 0], cov[:, 1, 1] = 1.0, 50 * noise * tracked
        loss, w, out = np.zeros(len(filters)), start, np.full(n, np.nan)
        for k in range(n):
            if k >= healthy:
                f = mean @ h[k] + law[k]
                out[k] = w / w.sum() @ f
                loss = s.discount * loss + np.abs(f - y[k])
                w = online_weights(loss[None], s.rate)[0]
            cov[:, 0, 0] += filters[:, 0]
            cov[:, 1, 1] += filters[:, 1] * tracked
            ph = cov @ h[k]
            var = ph @ h[k] + noise
            e = np.clip(r[k] - mean @ h[k], -s.clip * np.sqrt(var), s.clip * np.sqrt(var))
            gain = ph / var[:, None]
            mean = mean + gain * e[:, None]
            cov = cov - gain[:, :, None] * ph[:, None, :]
        return out

    level_only = np.array([(v, 0.0) for v in sorted(set(DEFAULT_BANK[:, 0]))])
    start5 = (level_only[:, 0] == 3e-3).astype(float)
    return {
        "Proposed": bank(DEFAULT_BANK, 1, initial_weights(DEFAULT_BANK)),
        "Constant exponents": bank(level_only, 1, start5),
        "Frozen exponents": bank(level_only, 0, start5),
    }


def envelope_order_spectrum(path, hz, orders):
    """Amplitude of the envelope (4-20 kHz) in orders of the shaft speed measured with the tachometer."""
    x = read(path, "H")
    e = np.abs(hilbert(sosfiltfilt(butter(4, [4000, 20000], "band", fs=FS, output="sos"), x)))
    e -= e.mean()
    amplitude = np.abs(np.fft.rfft(e * np.hanning(len(e)))) / len(e) * 4
    tacho = np.ravel(loadmat(path, variable_names=["tacho"])["tacho"]).astype(float)
    threshold = (tacho.max() + tacho.min()) / 2
    up = np.where((tacho[1:] > threshold) & (tacho[:-1] <= threshold))[0]
    up = up[np.r_[True, np.diff(up) > FS / hz / 2]]
    shaft = FS / np.median(np.diff(up)) if len(up) > 3 else hz
    order = np.fft.rfftfreq(len(e), 1 / FS) / shaft
    out = np.zeros(len(orders))
    for i, o in enumerate(orders):
        m = (order >= o - 0.01) & (order < o + 0.01)
        out[i] = amplitude[m].max() if m.any() else 0.0
    return out


def spectrum(path, channel="H"):
    return welch(read(path, channel), FS, nperseg=2048)
