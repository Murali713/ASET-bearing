"""Figures of the forecasts, the comparison, the limit forecasts and the ablation."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from common import BEARINGS, METHODS, RESULTS, load_forecasts, load_paderborn
from style import BEST, COLOR, colorbar, save, title

from aset.method import limit_probability

DB = 20 / np.log(10)
SHORT = dict(
    zip(
        METHODS,
        (
            "Proposed",
            "LS bank",
            "Boosting",
            "RLS",
            "Regression",
            "GRU",
            "Transformer",
            "Band line",
            "Gauss. proc.",
            "Quadratic",
            "Fixed",
            "Neural map",
            "None",
        ),
    )
)
COLORS = dict(
    zip(
        METHODS,
        (
            COLOR["red"],
            "#5F6B7A",
            COLOR["green"],
            "#3A86C8",
            COLOR["gold"],
            COLOR["purple"],
            COLOR["teal"],
            COLOR["brown"],
            "#8A9A2B",
            COLOR["pink"],
        )
        + (COLOR["blue"], "#D4574E", COLOR["orange"]),
    )
)
data = load_paderborn()
y = {b: data[b].level for b in BEARINGS}
forecasts = load_forecasts()
metrics = pd.read_csv(RESULTS / "metrics.csv")
RED, BLUE = COLOR["red"], COLOR["blue"]


def highlight(ax, text, x):
    """Mark the first row of a horizontal ranking as the best one."""
    ax.axhspan(-0.46, 0.46, color="#CDEBD3", zorder=0, lw=0)
    ax.text(x, 0, "\u2713 " + text, color=BEST, va="center")


def spectrum_maps():
    """Measured and forecast spectra of B13 (100 recordings) and their errors, 3 x 3 panels."""
    maps = np.load(RESULTS / "spectrum_maps_B13.npz")
    measured = maps["Measured"]
    n = len(measured)
    k = np.arange(n - 145, n - 45)
    reference = measured[60:200].mean(axis=0)
    error = {m: DB * np.abs(maps[m][k] - measured[k]) for m in maps.files if m != "Measured"}
    order = ["Measured", "Proposed"] + sorted((m for m in error if m not in ("Proposed", "Quadratic law")), key=lambda m: error[m].mean())
    # marked interval: most of the other methods exceed 6 dB in more than 35 % of the bands
    exceeded = np.mean([error[m] > 6 for m in order[2:]], axis=0) > 0.5
    marked = np.where(exceeded.mean(axis=1) > 0.35)[0]
    x0, x1 = marked.min() - 1, marked[marked < marked.min() + 25].max() + 1
    inside = {m: round(float(error[m][x0 : x1 + 1].mean()), 2) for m in order[1:]}
    print("error over the map (dB):", {m: round(float(error[m].mean()), 2) for m in order[1:]}, "\nmarked interval:", inside)
    for name, kind in (("fig12_forecastmaps", "level"), ("fig12_errormaps", "error")):
        fig, axes = plt.subplots(3, 3, figsize=(7.2, 3.8), gridspec_kw=dict(wspace=0.10, hspace=0.42))
        for i, m in enumerate(order):
            ax, (row, col), best = axes.flat[i], divmod(i, 3), m == "Proposed"
            grid = (np.arange(100), np.arange(32) + 0.5)
            if kind == "level" or i == 0:
                level = DB * (maps[m][k] - reference)
                image = ax.pcolormesh(*grid, level.T, cmap="turbo", vmin=-3, vmax=36, shading="auto", rasterized=True)
                bar = image if kind == "level" else None
            else:
                bar = ax.pcolormesh(*grid, error[m].T, cmap="inferno_r", vmin=0, vmax=10, shading="auto", rasterized=True)
            title(ax, f"({'abcdefghi'[i]}) {'Proposed (ASET)' if best else m}", color=BEST if best else "black")
            ax.set(xticks=(0, 25, 50, 75), yticks=(0, 10, 20, 30))
            if col:
                ax.set_yticklabels(())
            else:
                ax.set_ylabel("kHz")
            if row < 2:
                ax.set_xticklabels(())
            else:
                ax.set_xlabel("Recording")
            if i == 0:
                continue
            edge = BEST if best else "white" if kind == "level" else "#1F6FD0"
            ax.add_patch(
                Rectangle((x0, 3), x1 - x0, 28.6, fc="none", ec=edge, lw=2.2, ls="-" if best else (0, (3, 1.6)), zorder=8)
            )
            box = dict(fc=BEST if best else "white", ec=BEST if best else "black", lw=1, pad=2.4)
            text = ("\u2713 " if best else "") + f"{error[m].mean():.2f} dB"
            ax.text(
                0.97,
                0.05,
                text,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                color="white" if best else "black",
                bbox=box,
                zorder=9,
            )
            if best:
                for s in ax.spines.values():
                    s.set(color=BEST, linewidth=3)
        colorbar(fig, bar, axes[0, 2], (0, 10, 20, 30) if kind == "level" else (0, 2, 4, 6, 8, 10), "dB", bottom=axes[2, 2])
        save(fig, name)


def theory():
    steps, bias, gain = (pd.read_csv(RESULTS / f"{n}.csv") for n in ("error_by_step", "bias", "gain"))
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.2), gridspec_kw=dict(wspace=0.42))
    centers = (0.025, 0.075, 0.125, 0.175, 0.225, 0.275, 0.36)
    for m, color, marker, name in (
        ("Fixed correction", BLUE, "s", "fixed correction"),
        ("Frozen exponents", COLOR["orange"], "^", "frozen exponents"),
        ("Proposed", RED, "o", "proposed"),
    ):
        t = steps[steps.method == m]
        a.errorbar(centers, t["mean"], yerr=t["sem"], color=color, marker=marker, ms=5, lw=1.7, capsize=2.5, label=name)
    a.set(xlabel="Speed step $|\\delta|$", ylabel="Error (ln units)", ylim=(0, 0.27), xlim=(0, 0.4))
    title(a, "(a) Error and step")
    b.axhline(0, color="black", lw=1, ls="--")
    b.plot([-0.8, 2.6], [-0.8, 2.6], color="black", lw=1.2)
    b.plot(bias.change, bias.slope_fixed, "s", ms=5, color=BLUE, mec="black", mew=0.5)
    b.plot(bias.change, bias.slope_proposed, "o", ms=5, color=RED, mec="black", mew=0.5)
    b.set(xlabel="Exponent change $\\Delta q$", ylabel="Residual slope", xlim=(-0.8, 2.75), ylim=(-0.9, 2))
    title(b, "(b) Bias slope")
    c.plot([1e-5, 1], [1e-5, 1], color="black", lw=1.2)
    positive = gain[gain.measured > 0]
    c.loglog(positive.predicted, positive.measured, "D", ms=5, color=COLOR["green"], mec="black", mew=0.5)
    ticks = (1e-4, 1e-3, 1e-2, 1e-1)
    c.set(
        xlabel="$\\Delta q^2\\,s_\\delta^2$",
        ylabel="Measured gain",
        xlim=(6e-5, 0.15),
        ylim=(6e-5, 0.15),
        xticks=ticks,
        yticks=ticks,
    )
    c.minorticks_off()
    title(c, "(c) Squared-error gain")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig10_theorytest")


def comparison():
    mae = metrics.pivot(index="bearing", columns="method", values="mae").loc[BEARINGS, METHODS]
    order = mae.mean().sort_values().index
    fig = plt.figure(figsize=(7.2, 5.3))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.25), hspace=0.55, wspace=0.50, width_ratios=(1.45, 1))
    ax, rng = fig.add_subplot(grid[0, :]), np.random.default_rng(0)
    line = dict(lw=1.1)
    for k, m in enumerate(order):
        box = dict(fc=COLORS[m], alpha=0.35, ec="black", lw=1.1)
        median = dict(color="black", lw=1.8)
        ax.boxplot(
            mae[m],
            positions=[k],
            widths=0.6,
            patch_artist=True,
            showfliers=False,
            medianprops=median,
            boxprops=box,
            whiskerprops=line,
            capprops=line,
        )
        ax.plot(k + rng.uniform(-0.17, 0.17, len(mae)), mae[m], "o", ms=3.2, color=COLORS[m], mec="black", mew=0.35, zorder=5)
        ax.plot(k, mae[m].mean(), "D", ms=5.2, mfc="white", mec="black", mew=1.3, zorder=6)
    ax.set(xticks=range(len(order)), ylabel="Error (ln units)", ylim=(0, 0.36), xlim=(-0.6, len(order) - 0.4))
    ax.set_xticklabels([SHORT[m] for m in order], rotation=28, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.axvspan(-0.45, 0.45, color="#CDEBD3", zorder=0, lw=0)
    ax.text(0, 0.335, "\u2713 best", color=BEST, ha="center", va="center")
    ax.get_xticklabels()[0].set_color(BEST)
    title(ax, "(a) Next-recording error of 16 bearings")

    ax = fig.add_subplot(grid[1, 0])
    reduction = (100 * mae[order].sub(mae.Proposed, axis=0) / mae[order]).drop(columns="Proposed").T
    image = ax.imshow(reduction, cmap="RdBu", vmin=-80, vmax=80, aspect="auto")
    ax.set(yticks=range(len(reduction)), yticklabels=[SHORT[m] for m in reduction.index], xticks=range(16), xlabel="Bearing")
    ax.set_xticklabels([b[1:] for b in reduction.columns], rotation=90)
    ax.tick_params(length=0)
    ax.axvline(9.5, color="black", lw=1.5)
    fig.colorbar(image, ax=ax, pad=0.02, ticks=(-50, 0, 50))
    title(ax, "(b) Reduction by proposed (%)")

    ax = fig.add_subplot(grid[1, 1])
    ranks = pd.read_csv(RESULTS / "ranks.csv", index_col=0)
    cd = ranks.critical_difference.iloc[0]
    for k, (m, v) in enumerate(ranks["rank"].items()):
        ax.plot([v - cd / 2, v + cd / 2], [k, k], color=COLORS[m], lw=3.2, alpha=0.45, solid_capstyle="round")
        ax.plot(v, k, "o", ms=7, color=COLORS[m], mec="black", mew=0.8)
    ax.axvline(ranks["rank"].iloc[0] + cd / 2, color=RED, ls="--", lw=1.4)
    ax.set(
        yticks=range(len(ranks)),
        yticklabels=[SHORT[m] for m in ranks.index],
        xlabel="Average rank",
        xlim=(-1.4, 14.6),
        xticks=(1, 4, 8, 12),
    )
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    highlight(ax, "best", 4.6)
    title(ax, "(c) Ranks, Nemenyi test")
    save(fig, "fig13_comparison")


def limits():
    fig = plt.figure(figsize=(7.2, 4.9))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.75), hspace=0.48, wspace=0.46)
    ax, level = fig.add_subplot(grid[0, :]), y["B08"].max(axis=1)
    k = np.arange(len(level) - 90, len(level))
    for m, color, width in (("Fixed correction", BLUE, 1.5), ("Proposed", RED, 1.8)):
        ax.plot(limit_probability(level, forecasts[1, m, "B08"].max(axis=1), 5, k), color=color, lw=width, zorder=4)
    ax.fill_between(np.arange(90), -0.03, 1.03, where=level[k] > np.log(5), step="mid", color="#F6C9A8", zorder=1, lw=0)
    ax.set(xlim=(0, 89), ylim=(-0.03, 1.03), xlabel="Last 90 recordings of B08", ylabel="Probability")
    title(ax, "(a) RMS above 5 g at the next setting")
    handles = [
        Line2D([], [], color=BLUE, lw=1.6, label="fixed"),
        Line2D([], [], color=RED, lw=1.8, label="proposed"),
        Patch(fc="#F6C9A8", ec="black", label="exceeded"),
    ]
    ax.legend(handles=handles, loc="lower right", ncol=3, bbox_to_anchor=(1.0, 1.02), handlelength=1.3)

    table = pd.read_csv(RESULTS / "limits.csv").groupby(["bearing", "method"])[["brier", "missed", "false"]].mean()
    table = 100 * table.groupby("method").mean().sort_values("brier")
    names, rows = [SHORT[m] for m in table.index], np.arange(len(table))
    left, right = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    left.barh(rows, table.brier, color=[COLORS[m] for m in table.index], ec="black", lw=1, height=0.7)
    for k, v in enumerate(table.brier):
        left.text(v + 0.08, k, f"{v:.1f}", va="center")
    left.set(xlabel="Brier score \u00d7100", xlim=(0, 7.2))
    highlight(left, "best", 3.0)
    title(left, "(b) Limit forecast error")
    right.barh(rows - 0.2, table.missed, 0.38, color=RED, ec="black", lw=0.9)
    right.barh(rows + 0.2, table.false, 0.38, color=BLUE, ec="black", lw=0.9)
    right.set(xlabel="Share (%)", xlim=(0, 70))
    handles = [Patch(fc=RED, ec="black", label="missed"), Patch(fc=BLUE, ec="black", label="false")]
    right.legend(handles=handles, loc="upper right", bbox_to_anchor=(1, 0.90), handlelength=1, borderpad=0.25, labelspacing=0.15)
    highlight(right, "fewest", 17)
    title(right, "(c) Alarms at probability 0.5")
    for ax in (left, right):
        ax.set(yticks=rows, yticklabels=names)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
    save(fig, "fig14_limit")


def ablation():
    error = pd.read_csv(RESULTS / "ablation.csv").groupby("variant").mae.mean()
    full = error["Full method (Proposed)"]
    sweeps = pd.read_csv(RESULTS / "sweeps.csv")
    robustness = pd.read_csv(RESULTS / "robustness.csv").groupby(["kind", "method", "value"]).mae.mean()
    names = {
        "Without exponent states": "all exponents",
        "Without speed-exponent state": "speed exponent",
        "Constant exponents": "exponent drift",
        "Without discount": "discount",
        "Without load-exponent states": "load exponents",
        "Equal weights": "weights",
        "Single filter": "bank",
        "Best filter only": "mixing",
        "Without zero-variance filters": "zero variance",
        "Without innovation clipping": "clipping",
        "Without healthy law": "healthy law",
    }
    fig = plt.figure(figsize=(7.2, 4.4))
    grid = fig.add_gridspec(2, 3, hspace=0.52, wspace=0.52, height_ratios=(1.15, 1))
    ax = fig.add_subplot(grid[0, :2])
    change = [100 * (error[v] / full - 1) for v in names]
    ax.barh(
        range(len(names)),
        change,
        color=[RED if v > 20 else COLOR["orange"] if v > 4 else BLUE for v in change],
        ec="black",
        lw=1,
        height=0.7,
    )
    for k, v in enumerate(change):
        ax.text(max(v, 0) + 0.8, k, f"{v:+.1f}".replace("-", "\u2212"), va="center")
    ax.set(yticks=range(len(names)), yticklabels=names.values(), xlabel="Error increase (%)", xlim=(-1, 58))
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    title(ax, "(a) Removed component")

    ax = fig.add_subplot(grid[0, 2])
    discounts, rates = (0.9, 0.95, 0.98, 1.0), (0.5, 1.0, 2.0, 4.0)
    t = sweeps[sweeps.setting == "discount and rate"].groupby("value").mae.mean()
    z = 100 * np.array([[t[f"{a}|{r}"] for r in rates] for a in discounts])
    ax.imshow(z, cmap="YlGnBu", aspect="auto", vmin=8.2, vmax=9.2)
    for r in range(4):
        for c in range(4):
            ax.text(c, r, f"{z[r, c]:.1f}", ha="center", va="center", color="white" if z[r, c] > 8.7 else "black")
    ax.add_patch(Rectangle((1.5, 0.5), 1, 1, fc="none", ec=RED, lw=2.4))
    ax.set(xticks=range(4), xticklabels=[f"{r:g}" for r in rates], yticks=range(4), yticklabels=[f"{a:g}" for a in discounts])
    ax.set(xlabel="$\\eta$", ylabel="$\\lambda$")
    ax.tick_params(length=0)
    title(ax, "(b) Error \u00d7100")

    ax = fig.add_subplot(grid[1, 0])
    t = sweeps[sweeps.setting == "filters"].assign(value=lambda d: d.value.astype(int)).groupby("value").mae.mean()
    ax.plot(range(5), 100 * t.values, "o-", color=COLOR["purple"], lw=1.9, ms=6)
    ax.plot(3, 100 * t[35], "o", ms=9, mfc="none", mec=RED, mew=2)
    ax.set(
        xticks=range(5), xticklabels=t.index, xlabel="Filters $J$", ylabel="Error \u00d7100", ylim=(8.2, 8.75), xlim=(-0.4, 4.4)
    )
    title(ax, "(c) Bank size")

    fixed = metrics[metrics.method == "Fixed correction"].mae.mean()
    for j, (kind, label, name, scale, first) in enumerate(
        (
            ("input", "Input noise (%)", "(d) Speed, load noise", 100, 0),
            ("thinning", "Thinning factor", "(e) Sampling interval", 1, 1),
        )
    ):
        ax = fig.add_subplot(grid[1, 1 + j])
        for m, start, color, marker in (("Proposed", full, RED, "o"), ("Fixed correction", fixed, BLUE, "s")):
            r = robustness[kind, m]
            ax.plot(
                np.r_[first, r.index * scale],
                100 * np.r_[start, r.values],
                marker + "-",
                color=color,
                lw=1.9,
                ms=5,
                label=m.split()[0].lower(),
            )
        ax.set(xlabel=label, ylim=(0, 28), xticks=(0, 5, 10) if j == 0 else (1, 2, 3, 4))
        title(ax, name)
        if j == 0:
            ax.legend(loc="lower right", handlelength=1.2, borderpad=0.25, labelspacing=0.15)
    save(fig, "fig15_ablation")


def traces():
    fig, axes = plt.subplots(
        3, 2, figsize=(7.2, 3.1), sharex="col", gridspec_kw=dict(height_ratios=(0.6, 1.25, 0.8), hspace=0.16, wspace=0.2)
    )
    z = np.arange(60)
    for j, b in enumerate(("B08", "B10")):
        k = np.arange(len(data[b]) - 60, len(data[b]))
        level = y[b][k, 0]
        fixed, proposed = forecasts[1, "Fixed correction", b][k, 0], forecasts[1, "Proposed", b][k, 0]
        top, middle, bottom = axes[:, j]
        top.step(z, data[b].speed[k] / 1000, color=COLOR["orange"], lw=1.5, where="mid")
        top.set(ylim=(1.3, 3.2), yticks=(2, 3))
        title(top, f"({'ab'[j]}) Bearing {b}, sensor A")
        middle.plot(np.exp(level), color="black", lw=2.6)
        middle.plot(np.exp(fixed), color=BLUE, lw=1.4, ls=(0, (3, 1.2)))
        middle.plot(np.exp(proposed), color=RED, lw=1.5)
        bottom.bar(z - 0.21, 100 * np.abs(np.expm1(fixed - level)), 0.42, color=BLUE)
        bottom.bar(z + 0.21, 100 * np.abs(np.expm1(proposed - level)), 0.42, color=RED)
        bottom.set(xlabel="Last 60 recordings", xlim=(-0.7, 59.7))
    for ax, label in zip(axes[:, 0], ("kr/min", "RMS (g)", "Error (%)")):
        ax.set_ylabel(label)
    fig.align_ylabels()
    handles = [
        Line2D([], [], color="black", lw=2.6, label="measured"),
        Line2D([], [], color=BLUE, lw=1.6, ls=(0, (3, 1.2)), label="fixed correction"),
        Line2D([], [], color=RED, lw=1.6, label="proposed"),
        Line2D([], [], color=COLOR["orange"], lw=1.6, label="speed"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.94))
    save(fig, "fig09_traces")


if __name__ == "__main__":
    spectrum_maps()
    theory()
    comparison()
    limits()
    ablation()
    traces()
