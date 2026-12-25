"""Compared forecasting methods trained on other bearings: gradient boosting, GRU and transformer.

Every model learns the residual of the fixed correction. For a selection bearing it is trained on the other nine
selection bearings; for a held-out bearing it is trained on the ten selection bearings."""

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from .baselines import HEALTHY
from .evaluation import late_error
from .method import fit_healthy_law

torch.set_num_threads(1)
WINDOW = 20  # recordings seen by the learned models
BANDS = ((0, 2), (2, 8), (8, 16))  # 0-4, 4-16 and 16-32 kHz as indices of 2 kHz bands
BOOSTING_SETTINGS = (
    dict(learning_rate=0.05, max_iter=150, max_leaf_nodes=15),
    dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=31),
    dict(learning_rate=0.03, max_iter=100, max_leaf_nodes=7, l2_regularization=10),
)


def _band_levels(power):
    p = np.stack([power[:, c, lo:hi].sum(axis=1) for c in range(2) for lo, hi in BANDS], axis=1)
    return np.log(np.maximum(p, 1e-12))


def _pad(forecast, horizon):
    return np.vstack([np.full((HEALTHY - 1 + horizon, 2), np.nan), forecast])


# Gradient boosting -----------------------------------------------------------------------------------------------
def boosting_features(x, y, power, temperature, fixed, horizon):
    """One row per recording and sensor: features at the forecast origin and at the new condition."""
    slope = fit_healthy_law(x[:HEALTHY], y[:HEALTHY], 0.05)[1:]
    residual, bands = y - x @ slope, _band_levels(power)
    rows, target, base = [], [], []
    for k in range(HEALTHY - 1 + horizon, len(x)):
        end = k - horizon + 1
        past = np.arange(end - WINDOW, end)
        center = x[past].mean(axis=0)
        c = x[past] - center
        local = np.linalg.solve(c.T @ c + 0.1 * np.eye(3), c.T @ (residual[past] - residual[past].mean(axis=0)))
        for s in range(2):
            mean = residual[past, s].mean()
            forecast = mean + (x[k] - center) @ local[:, s] + x[k] @ slope[:, s]
            rows.append(
                np.r_[
                    x[k],
                    x[k] - center,
                    residual[past[-1], s] - mean,
                    residual[past[-5:], s].mean() - mean,
                    residual[past, s].std(),
                    y[past].mean(axis=0),
                    bands[past].mean(axis=0),
                    temperature[end - 1],
                    slope[:, s],
                    local[:, s],
                    forecast - fixed[k, s],
                    s,
                ]
            )
            target.append(y[k, s])
            base.append(fixed[k, s])
    return np.array(rows), np.array(target), np.array(base)


def _fit_boosting(data, names, settings):
    x = np.vstack([data[b][0] for b in names])
    residual = np.concatenate([data[b][1] - data[b][2] for b in names])
    weight = np.concatenate([np.full(len(data[b][1]), 1e3 / len(data[b][1])) for b in names])  # equal bearing weight
    return HistGradientBoostingRegressor(loss="absolute_error", random_state=0, **settings).fit(x, residual, sample_weight=weight)


def boosting_forecast(model, data, horizon):
    return _pad((model.predict(data[0]) + data[2]).reshape(-1, 2), horizon)


def train_boosting(data, names, levels, horizon):
    """Select the settings by three-fold validation over the training bearings and fit the final model."""
    scores = []
    for settings in BOOSTING_SETTINGS:
        errors = []
        for fold in (names[::3], names[1::3], names[2::3]):
            model = _fit_boosting(data, [b for b in names if b not in fold], settings)
            errors += [late_error(boosting_forecast(model, data[b], horizon), levels[b]) for b in fold]
        scores.append(np.mean(errors))
    return _fit_boosting(data, names, BOOSTING_SETTINGS[int(np.argmin(scores))])


# Networks --------------------------------------------------------------------------------------------------------
def network_inputs(x, y, power, temperature, fixed, horizon):
    """Sequence of the last 20 recordings, context vector of the new condition, and target."""
    slope = fit_healthy_law(x[:HEALTHY], y[:HEALTHY], 0.05)[1:]
    residual, bands, temp = y - x @ slope, _band_levels(power), temperature[:, None] / 50
    seq, context, target = [], [], []
    for k in range(HEALTHY - 1 + horizon, len(x)):
        past = np.arange(k - horizon + 1 - WINDOW, k - horizon + 1)
        mean = residual[past].mean(axis=0)
        seq.append(np.c_[x[past], (residual[past] - mean) * 5, bands[past] - bands[past].mean(axis=0), temp[past]])
        context.append(np.r_[x[k], x[k] - x[past].mean(axis=0), slope.ravel(), mean, bands[past].mean(axis=0) / 5])
        target.append(y[k] - fixed[k])
    return [torch.tensor(np.array(a), dtype=torch.float32) for a in (seq, context, target)]


class ForecastNetwork(nn.Module):
    """Sequence encoder (GRU or transformer) followed by a small network that also receives the new condition."""

    def __init__(self, kind, width=48, inputs=12, context=20):
        super().__init__()
        self.kind = kind
        self.inp = nn.Linear(inputs, width)
        if kind == "gru":
            self.enc = nn.GRU(width, width, batch_first=True)
        else:
            self.pos = nn.Parameter(torch.randn(1, WINDOW, width) * 0.02)
            layer = nn.TransformerEncoderLayer(width, 4, 96, 0.1, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.Linear(width + context, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 2))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, seq, context):
        z = self.inp(seq)
        z = self.enc(z)[0][:, -1] if self.kind == "gru" else self.enc(z + self.pos).mean(dim=1)
        return self.out(torch.cat([z, context], dim=1))


def _network_forecast(model, data, fixed, horizon):
    net, mean, sd = model
    net.eval()
    context = (data[1] - mean) / sd
    with torch.no_grad():
        parts = [net(data[0][i : i + 4096], context[i : i + 4096]) for i in range(0, len(context), 4096)]
    return torch.cat(parts).numpy() + fixed[HEALTHY - 1 + horizon :]


def _train_network(kind, data, names, seed, levels, fixed, horizon, epochs=25, batches=100, patience=5):
    """AdamW on the absolute error with early stopping on two training bearings."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    validation = list(rng.permutation(names)[:2])
    fit = [b for b in names if b not in validation]
    context = torch.cat([data[b][1] for b in fit])
    model = (ForecastNetwork(kind), context.mean(dim=0), context.std(dim=0) + 0.05)
    net, mean, sd = model
    optimizer = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)

    def score():
        return np.mean(
            [late_error(_pad(_network_forecast(model, data[b], fixed[b], horizon), horizon), levels[b]) for b in validation]
        )

    def weights():
        return {k: v.clone() for k, v in net.state_dict().items()}

    best, state, bad = score(), weights(), 0
    for _ in range(epochs):
        net.train()
        for _ in range(batches):
            pick = [(b, rng.integers(0, len(data[b][2]), 32)) for b in fit]
            seq, ctx, target = [torch.cat([data[b][a][i] for b, i in pick]) for a in range(3)]
            loss = (net(seq, (ctx - mean) / sd) - target).abs().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        value = score()
        if value < best:
            best, state, bad = value, weights(), 0
        else:
            bad += 1
        if bad >= patience:
            break
    net.load_state_dict(state)
    return model


def train_networks(kind, data, names, levels, fixed, horizon, seeds=3):
    return [_train_network(kind, data, names, s, levels, fixed, horizon) for s in range(seeds)]


def ensemble_forecast(models, data, fixed, horizon):
    """Mean forecast of the networks trained with different seeds."""
    base = fixed[HEALTHY - 1 + horizon :]
    parts = [_network_forecast(m, data, np.zeros_like(fixed), horizon) for m in models]
    return _pad(np.mean(parts, axis=0) + base, horizon)
