"""Numerical checks of the bias equation and of the condition for a gain from exponent tracking (Section 6.5).

Requires the results of exponents.py, forecast.py and ablation.py."""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from common import BEARINGS, RESULTS, VARYING_SPEED, load_forecasts, load_paderborn

from aset.baselines import BASE_WINDOW, fixed_correction
from aset.exponents import detrended_windows, slope
from aset.method import ASET, Settings, fit_healthy_law

data = load_paderborn()
forecasts = load_forecasts()
frozen = np.load(RESULTS / "forecasts_frozen_exponents.npz")
exponents = pd.read_csv(RESULTS / "exponents.csv")
exponents = exponents[exponents.signal == "0-32 kHz"].set_index(["bearing", "sensor"])
s = Settings()


def tracked_step_variance(u, start):
    """Mean squared speed step seen by the best exponential level tracker."""
    best = np.inf
    for gain in np.linspace(0.05, 0.95, 10):
        level, steps = u[0], []
        for v in u[1:]:
            steps.append(v - level)
            level += gain * (v - level)
        best = min(best, np.mean(np.array(steps)[start:] ** 2))
    return best


steps, bias, gain = [], [], []
for b in VARYING_SPEED:
    x, y = data[b].conditions, data[b].level
    n = len(y)
    law = fit_healthy_law(x[: s.healthy], y[: s.healthy], s.ridge)
    residual = y - np.c_[np.ones(n), x] @ law
    k = np.arange(int(np.ceil(0.8 * n)), n)
    step = x[k, 0] - np.array([x[j - BASE_WINDOW : j, 0].mean() for j in k])
    p = {
        "Fixed correction": fixed_correction(x, y, 1),
        "Frozen exponents": frozen[b],
        "Proposed": forecasts[1, "Proposed", b],
    }
    for m, f in p.items():
        for c in range(2):
            steps += [dict(bearing=b, method=m, step=abs(d), error=abs(e)) for d, e in zip(step, y[k, c] - f[k, c])]
    variance = tracked_step_variance(x[:, 0], int(0.8 * n))
    late = np.arange(int(0.8 * n), n)
    for c, sensor in enumerate("AC"):
        change = exponents.loc[(b, sensor), "damaged"] - law[1, c]
        bias.append(
            dict(
                bearing=b,
                sensor=sensor,
                change=change,
                slope_fixed=np.polyfit(step, y[k, c] - p["Fixed correction"][k, c], 1)[0],
                slope_proposed=np.polyfit(step, y[k, c] - p["Proposed"][k, c], 1)[0],
            )
        )
        dq = slope(detrended_windows(x, y[:, c], late)) - law[1, c]
        mse = {m: ((p[m][late, c] - y[late, c]) ** 2).mean() for m in ("Frozen exponents", "Proposed")}
        gain.append(
            dict(
                bearing=b,
                sensor=sensor,
                exponent_change=dq,
                step_variance=variance,
                noise=residual[: s.healthy, c].var(),
                predicted=dq**2 * variance,
                measured=mse["Frozen exponents"] - mse["Proposed"],
            )
        )
steps, bias, gain = pd.DataFrame(steps), pd.DataFrame(bias), pd.DataFrame(gain)
steps["bin"] = pd.cut(steps.step, [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.8])
grouped = (
    steps.groupby(["method", "bin", "bearing"], observed=True)
    .error.mean()
    .groupby(["method", "bin"], observed=True)
    .agg(["mean", "sem"])
)
grouped.to_csv(RESULTS / "error_by_step.csv")
bias.to_csv(RESULTS / "bias.csv", index=False)
gain.to_csv(RESULTS / "gain.csv", index=False)
print("bias: correlation of exponent change and residual slope", round(pearsonr(bias.change, bias.slope_fixed)[0], 3))
print(
    "median |residual slope|, fixed and proposed:",
    bias.slope_fixed.abs().median().round(3),
    bias.slope_proposed.abs().median().round(3),
)
print("gain: correlation of prediction and measurement", round(pearsonr(gain.predicted, gain.measured)[0], 3))
v, var, sd2 = gain.noise.median(), gain.step_variance.median(), 1e-3
threshold = np.sqrt(sd2 / 2 + np.sqrt(sd2**2 / 4 + sd2 * v / var))
print(f"condition of Proposition 2: V = {v:.4f}, step variance = {var:.3f}, |exponent change| > {threshold:.3f}")

# discounted and total loss of the combined forecast relative to the best filter of the bank (Theorem 1)
ratios = []
for b in BEARINGS:
    y = data[b].level
    model = ASET().fit(data[b].conditions, y)
    combined, single = model.forecast(1), model.filter_forecasts(1)
    k = np.arange(s.healthy, len(y))
    e, f = np.abs(combined[k] - y[k]), np.abs(single[k] - y[k][:, :, None])
    loss, losses, ratio = np.zeros(2), np.zeros(f.shape[1:]), []
    scale, excess, bound = np.full(2, 1e-3), np.zeros(2), []
    for u, v in zip(e, f):
        c = s.rate / (s.discount * scale)  # c_k of Theorem 1
        loss, losses = s.discount * loss + u, s.discount * losses + v
        excess = s.discount * excess + c * np.ptp(v, axis=1) ** 2 / 8
        scale = np.maximum(losses.min(axis=1) / 20, 1e-3)
        ratio.append(loss / losses.min(axis=1))
        bound.append((losses.min(axis=1) + scale * np.log(f.shape[2]) / s.rate + excess) / loss)
    bound = np.array(bound)[100:]  # the first recordings are excluded: the weight of the initial scale has decayed
    assert bound.min() >= 1, "Theorem 1"
    ratios.append(dict(bearing=b, discounted=np.median(ratio), bound=np.median(bound), total=(e.mean(axis=0) / f.mean(axis=0).min(axis=1)).mean()))
ratios = pd.DataFrame(ratios)
ratios.to_csv(RESULTS / "loss_ratio.csv", index=False)
print("loss relative to the best filter, median over the bearings:", ratios[["discounted", "total", "bound"]].median().round(3).to_dict())
