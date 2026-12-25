"""Figures of the source model, the speed exponents and the spectra over life."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter

from common import RESULTS, VARYING_SPEED, load_paderborn
from style import COLOR, colorbar, save, title

from aset import unsw
from aset.data import ONSET
from aset.exponents import detrended_windows, slope, stages

data = load_paderborn()
exponents = pd.read_csv(RESULTS / "exponents.csv")
exponents = exponents[exponents.signal == "0-32 kHz"]


def source_model():
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 1.95), gridspec_kw=dict(wspace=0.66))
    share = np.linspace(0, 1, 100)
    for q, c, x, y in ((4, "red", 0.55, 3.05), (3, "purple", 0.80, 2.88), (2, "blue", 0.80, 1.42)):
        a.plot(share, 1 + (q - 1) * share, color=COLOR[c], lw=2)
        a.text(x, y, str(q), color=COLOR[c], ha="center", va="center")
    a.set(
        xlabel="Fault share $\\pi$", ylabel="Exponent $q$", xlim=(0, 1), ylim=(0.8, 4.2), yticks=(1, 2, 3, 4), xticks=(0, 0.5, 1)
    )
    title(a, "(a) Exponent")
    ratio = np.linspace(1, 2, 50)
    for d, c, x, y in ((0.25, "blue", 1.95, 7), (0.5, "purple", 1.95, 28.5), (1, "red", 1.70, 88)):
        b.plot(ratio, 100 * (ratio**d - 1), color=COLOR[c], lw=2)
        b.text(x, y, f"{d:g}", color=COLOR[c], ha="right", va="center")
    b.set(xlabel="Speed ratio $n'/n$", ylabel="Error (%)", xlim=(1, 2), ylim=(0, 119), xticks=(1, 1.5, 2))
    title(b, "(b) Fixed-slope bias")
    save(fig, "fig03_theory")


def exponent_change():
    fig = plt.figure(figsize=(7.2, 4.9))
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 1.12), hspace=0.5, wspace=0.42)
    for j, name in enumerate(("B11", "B10", "B06")):
        ax, b = fig.add_subplot(grid[0, j]), data[name]
        for index, color, marker, pos in zip(stages(b, ONSET[name]), ("blue", "red"), "o^", ((0.04, 0.95), (0.96, 0.05))):
            windows = detrended_windows(b.conditions, b.level[:, 0], index)
            x = np.vstack([p for p, _ in windows])
            y = np.concatenate([q for _, q in windows])
            coef = np.linalg.lstsq(x, y, rcond=None)[0]
            u, v = x[:, 0], y - x[:, 1:] @ coef[1:]
            ax.plot(u, v, marker, ms=2.6, color=COLOR[color], alpha=0.55, mew=0)
            t = np.quantile(u, (0.005, 0.995))
            ax.plot(t, coef[0] * t, color="black", lw=3.2)
            ax.plot(t, coef[0] * t, color=COLOR[color], lw=2)
            side = dict(ha="left", va="top") if color == "blue" else dict(ha="right", va="bottom")
            ax.text(*pos, f"$q$ = {coef[0]:.2f}", color=COLOR[color], transform=ax.transAxes, **side)
        limit = 1.25 * np.quantile(np.abs(v), 0.995)
        ax.set(xlabel="$\\Delta\\,\\ln n$", ylabel="$\\Delta\\,\\ln$ RMS" if j == 0 else "", ylim=(-limit, limit))
        title(ax, f"({'abc'[j]}) Bearing {name}")

    ax = fig.add_subplot(grid[1, 0])
    life = (
        pd.read_csv(RESULTS / "exponents_over_life.csv")
        .query("sensor == 'A'")
        .pivot(index="bearing", columns="decile", values="exponent")
    )
    healthy = exponents[exponents.sensor == "A"].set_index("bearing").healthy
    image = ax.imshow(
        life.loc[VARYING_SPEED].sub(healthy, axis=0).loc[VARYING_SPEED], cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto"
    )
    ax.set(yticks=range(11), yticklabels=VARYING_SPEED, xticks=(0, 4, 9), xticklabels=("10", "50", "100"), xlabel="Life (%)")
    ax.tick_params(length=0)
    title(ax, "(d) Exponent change")
    fig.colorbar(image, ax=ax, pad=0.03, ticks=(-1, 0, 1))

    for j, sensor in enumerate("AC"):
        ax = fig.add_subplot(grid[1, 1 + j])
        table = exponents[exponents.sensor == sensor].set_index("bearing").loc[VARYING_SPEED]
        for k, r in enumerate(table.itertuples()):
            color = COLOR["red" if r.change > 0 else "blue"]
            ax.plot([r.low, r.high], [k, k], color=color, lw=1.7)
            ax.plot(r.change, k, "o", ms=6, color=color if r.low > 0 or r.high < 0 else "white", mec=color, mew=1.6)
        ax.axvline(0, color="black", ls="--", lw=1.2)
        ax.axvline(table.change.median(), color=COLOR["orange"], lw=1.6)
        ax.set(yticks=range(11), yticklabels=VARYING_SPEED, ylim=(10.6, -0.6), xlabel="Damaged \u2212 healthy exponent")
        title(ax, f"({'ef'[j]}) Sensor {sensor}, 95% CI")
    handles = [
        Line2D([], [], marker="o", ls="", color=COLOR["blue"], label="healthy"),
        Line2D([], [], marker="^", ls="", color=COLOR["red"], label="damaged"),
        Line2D([], [], color=COLOR["orange"], lw=2, label="median change"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=COLOR["red"], mew=1.6, label="CI includes zero"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.935))
    save(fig, "fig05_exponents")


def unsw_exponents():
    table = pd.read_csv(unsw.LEVELS)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.25), sharey=True, gridspec_kw=dict(wspace=0.1))
    for j, (test, g) in enumerate(table.groupby("test")):
        stage_list = unsw.stages(g)
        cycles = [s.cycles.mean() / 1e6 for s in stage_list]
        for column, color, marker, name in (("H_rms", "red", "o", "horizontal"), ("V_rms", "blue", "s", "vertical")):
            q, variance, spread = unsw.stage_exponents(stage_list, column)
            se = np.sqrt(variance / spread)
            axes[j].errorbar(cycles, q, yerr=se, color=COLOR[color], marker=marker, ms=5, lw=1.6, capsize=2.5, label=name)
        axes[j].set_xlabel("Million cycles")
        axes[j].margins(x=0.09)
        title(axes[j], f"({'abcd'[j]}) Test {test[-1]}")
    axes[0].set(ylabel="Speed exponent $q$", ylim=(1.05, 2.35))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.98))
    save(fig, "fig07_unsw")


def spectra_over_life():
    """Band levels, band exponents and broadband exponent of four bearings, sensor A."""
    fig = plt.figure(figsize=(7.2, 5.5))
    grid = fig.add_gridspec(3, 4, height_ratios=(1.25, 1.25, 0.62), hspace=0.28, wspace=0.16)
    healthy = exponents[exponents.sensor == "A"].set_index("bearing").healthy
    for j, name in enumerate(("B08", "B09", "B10", "B13")):
        b = data[name]
        x, n = b.conditions, len(b)
        top, middle, bottom = (fig.add_subplot(grid[r, j]) for r in range(3))

        level = 10 * np.log10(b.power500[:, 0])
        edges = np.linspace(0, n, 111).astype(int)
        z = np.array([level[u:v].mean(axis=0) for u, v in zip(edges, edges[1:])]) - level[:60].mean(axis=0)
        im1 = top.pcolormesh(np.linspace(0, 100, 111), np.arange(65) / 2, z.T, cmap="turbo", vmin=-6, vmax=30, rasterized=True)
        title(top, f"({'abcd'[j]}) Level, {name}")

        logs = 0.5 * np.log(b.band_power(1)[:, 0])
        width = max(100, n // 9)
        ends = np.linspace(width, n, 34).astype(int)
        q = np.array([[slope(detrended_windows(x, logs[:, f], np.arange(k - width, k))) for k in ends] for f in range(32)])
        im2 = middle.pcolormesh(
            ends / n * 100,
            np.arange(32) + 0.5,
            gaussian_filter(q, (0.7, 0.5)),
            cmap="RdYlBu_r",
            vmin=-0.5,
            vmax=3.5,
            shading="auto",
            rasterized=True,
        )
        title(middle, f"({'efgh'[j]}) Exponent map")

        ends = np.arange(100, n + 1, 6)
        broad = [slope(detrended_windows(x, b.level[:, 0], np.arange(k - 100, k))) for k in ends]
        bottom.plot(ends / n * 100, broad, color=COLOR["purple"], lw=2)
        bottom.axhline(healthy[name], color=COLOR["blue"], ls="--", lw=1.6)
        bottom.set(ylim=(0, 2.3), yticks=(0, 1, 2), xlabel="Life (%)")
        title(bottom, f"({'ijkl'[j]}) Broadband $q$")

        for ax, label in ((top, "kHz"), (middle, "kHz"), (bottom, "$q$")):
            ax.set(xlim=(0, 100), xticks=(0, 50, 100))
            if ax is not bottom:
                ax.set(ylim=(0, 32), yticks=(0, 10, 20, 30))
                ax.set_xticklabels(())
            if j:
                ax.set_yticklabels(())
            else:
                ax.set_ylabel(label)
    colorbar(fig, im1, top, (0, 10, 20, 30), "dB")
    colorbar(fig, im2, middle, (0, 1, 2, 3), "$q$")
    save(fig, "fig08_timefreq")


if __name__ == "__main__":
    source_model()
    exponent_change()
    unsw_exponents()
    spectra_over_life()
