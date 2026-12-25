"""LaTeX tables of the paper from the result files. Output: results/tables/<name>.tex"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import BEARINGS, HELD_OUT, METHODS, RESULTS, SELECTION

from aset.evaluation import holm

OUT = RESULTS / "tables"
OUT.mkdir(exist_ok=True)
PROPOSED = r"\textbf{ASET (Proposed)}"
SHORT = ["LS bank", "Boost.", "RLS", "Regr.", "GRU", "Transf.", "Band", "GP", "Quad.", "Fixed", "Neural", "None"]
COMPARED = METHODS[1:]


def fmt(digits):
    return lambda v: f"{v:.{digits}f}"


f1, f2, f3, f4 = (fmt(d) for d in (1, 2, 3, 4))


def label(method):
    return PROPOSED if method == "Proposed" else method


def p_text(p):
    if np.isnan(p):
        return "--"
    return r"$<$0.001" if p < 0.001 else f3(p) if p < 0.1 else f2(p)


def minus(text):
    return text.replace("-", "$-$")


def bold(values, form, lowest=True):
    """Format values and mark all entries that equal the best one after rounding."""
    best = form(min(values) if lowest else max(values))
    return [rf"\textbf{{{form(v)}}}" if form(v) == best else form(v) for v in values]


def tests(table, methods, reference="Proposed"):
    """Holm-corrected Wilcoxon p values of the reference against every method."""
    return dict(zip(methods, holm([wilcoxon(table[reference] - table[m]).pvalue for m in methods])))


def write(name, caption, columns, head, rows, star=True, size="footnotesize", tabcolsep=None):
    env = "table*" if star else "table"
    sep = rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}" if tabcolsep else ""
    body = "\n".join(r if r == r"\midrule" or r.endswith(r"\\") else r + r"\\" for r in rows)
    text = (
        rf"\begin{{{env}}}[t]\centering\{size}{sep}" + "\n"
        rf"\caption{{{caption}}}\label{{tab:{name}}}" + "\n"
        rf"\begin{{tabular}}{{{columns}}}\toprule" + "\n"
        f"{head}" + r"\\\midrule" + "\n"
        f"{body}\n" + rf"\bottomrule\end{{tabular}}\end{{{env}}}"
    )
    (OUT / f"{name}.tex").write_text(text)
    print(text, "\n")


def per_bearing(mae):
    rows = [r"\multicolumn{14}{@{}l}{\textit{Bearings used for the selection of settings}}\\"]
    rows += [f"{b} & " + " & ".join(bold(mae.loc[b].tolist(), f3)) for b in SELECTION]
    rows += [r"\multicolumn{14}{@{}l}{\textit{Bearings not used for the selection of settings}}\\"]
    rows += [f"{b} & " + " & ".join(bold(mae.loc[b].tolist(), f3)) for b in HELD_OUT]
    lowest = mae.idxmin(axis=1)
    rows += [
        r"\midrule",
        "Mean & " + " & ".join(bold(mae.mean().tolist(), f3)),
        "Median & " + " & ".join(bold(mae.median().tolist(), f3)),
        "SD & " + " & ".join(f3(v) for v in mae.std()),
        "Mean, first group & " + " & ".join(bold(mae.loc[SELECTION].mean().tolist(), f3)),
        "Mean, second group & " + " & ".join(bold(mae.loc[HELD_OUT].mean().tolist(), f3)),
        "Average rank & " + " & ".join(bold(mae.rank(axis=1).mean().tolist(), f1)),
        "Lowest error & " + " & ".join(str(int((lowest == m).sum())) for m in METHODS),
    ]
    write(
        "perbearing",
        r"Next-recording error (mean absolute error of $\ln A$, last 20\% of life) for every Paderborn bearing and method. "
        r"Bold: lowest value of the row.",
        "@{}l" + "c" * 13 + "@{}",
        "Bearing & " + " & ".join([r"\textbf{Proposed}"] + SHORT),
        rows,
        tabcolsep="3.5pt",
    )


def metrics(table, mae):
    mean = table.groupby("method")[["mae", "rmse", "mape", "r2", "p95", "early", "middle"]].mean().loc[METHODS]
    columns = [bold(mean[c].tolist(), f1 if c == "mape" else f3, c != "r2") for c in mean]
    p, rng, rows = tests(mae, COMPARED), np.random.default_rng(0), []
    for i, m in enumerate(METHODS):
        a, b = mae.Proposed.to_numpy(), mae[m].to_numpy()
        draws = [100 * (1 - a[k].mean() / b[k].mean()) for k in rng.integers(0, 16, (4000, 16))]
        low, high = np.percentile(draws, [2.5, 97.5])
        tail = (
            f"{100 * (1 - a.mean() / b.mean()):.1f} [{low:.0f}, {high:.0f}] & {(a < b).sum()}/16 & {p_text(p[m])}"
            if i
            else "-- & -- & --"
        )
        rows.append(f"{label(m)} & " + " & ".join(c[i] for c in columns) + f" & {tail}")
    write(
        "metrics",
        r"Next-recording forecast: accuracy metrics averaged over 16 bearings. MAE, RMSE, $R^2$ and 95th percentile $e_{95}$ refer to "
        r"$\ln A$ in the last 20\% of life; MAPE refers to $A$. Early, middle: MAE in 0--30\% and 30--80\% of life. Reduction: decrease "
        r"of the MAE by the proposed method with 95\% bootstrap interval. Wins: bearings with a lower MAE of the proposed method. "
        r"$p$: Wilcoxon signed-rank test with Holm correction.",
        "@{}lcccccccccc@{}",
        r" & \multicolumn{5}{c}{Late life} & \multicolumn{2}{c}{MAE} & \multicolumn{3}{c}{Proposed against method}\\"
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(l){9-11}"
        "\n" + r"Method & MAE & RMSE & MAPE (\%) & $R^2$ & $e_{95}$ & Early & Middle & Reduction (\%) & Wins & $p$",
        rows,
    )


def horizons():
    e = pd.concat([pd.read_csv(RESULTS / f"{n}.csv") for n in ("forecasts", "forecasts_networks")])
    tables = {h: e[e.horizon == h].pivot(index="bearing", columns="method", values="mae") for h in (1, 20, 100)}
    p = {h: tests(t, COMPARED) for h, t in tables.items()}
    rows = []
    for m in METHODS:
        cells = [label(m)]
        for h, t in tables.items():
            mean = f3(t[m].mean())
            mean = rf"\textbf{{{mean}}}" if mean == f3(t[METHODS].mean().min()) else mean
            cells.append(rf"{mean} $\pm$ {t[m].std():.3f}")
            cells += (
                ["--", "--"] if m == "Proposed" else [minus(f1(100 * (1 - t.Proposed.mean() / t[m].mean()))), p_text(p[h][m])]
            )
        rows.append(" & ".join(cells))
    write(
        "horizon",
        r"Forecast error at three horizons (mean $\pm$ standard deviation over 16 bearings). Red.: reduction by the proposed method in "
        r"percent. $p$: Holm-corrected Wilcoxon test. Bold: lowest mean of the column.",
        "@{}lccccccccc@{}",
        r" & \multicolumn{3}{c}{1 recording} & \multicolumn{3}{c}{20 recordings} & \multicolumn{3}{c}{100 recordings}\\"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}" + "\nMethod" + r" & Error & Red. & $p$" * 3,
        rows,
    )


def limits():
    e = pd.read_csv(RESULTS / "limits.csv")
    by_limit = 100 * e.groupby(["method", "limit"]).brier.mean().unstack().loc[METHODS]
    mean = 100 * e.groupby(["bearing", "method"])[["brier", "missed", "false", "detection"]].mean().unstack()
    p = tests(mean["brier"], COMPARED)
    columns = [bold(by_limit[g].tolist(), f2) for g in by_limit]
    brier, missed, false, detection = (
        bold([mean[c][m].mean() for m in METHODS], f, c != "detection")
        for c, f in (("brier", f2), ("missed", f1), ("false", f1), ("detection", f1))
    )
    rows = [
        f"{label(m)} & "
        + " & ".join(c[i] for c in columns)
        + f" & {brier[i]} & {p_text(p[m]) if i else '--'} & {missed[i]} & {false[i]} & {detection[i]}"
        for i, m in enumerate(METHODS)
    ]
    write(
        "limit",
        r"Limit forecast in the second half of life: Brier score ($\times100$) by limit $g$, mean over 15 bearings, missed exceedances "
        r"and false alarms at an alarm probability of 0.5, and detected exceedances at a false-alarm rate of 5\%. $p$: Holm-corrected Wilcoxon test on the mean Brier score.",
        "@{}lcccccccccc@{}",
        r" & \multicolumn{6}{c}{Brier score ($\times$100)} & & \multicolumn{2}{c}{Alarm at 0.5} & Detected\\\cmidrule(lr){2-7}\cmidrule(lr){9-10}"
        "\n" + r"Method & 2 g & 3 g & 4 g & 5 g & 6 g & Mean & $p$ & Missed (\%) & False (\%) & at 5\% (\%)",
        rows,
    )


def spectra():
    e = pd.read_csv(RESULTS / "spectrum.csv").pivot_table(index=["band", "bearing"], columns="method", values="error_db")
    full = e.loc["0-32"]
    order = ["Proposed"] + full.mean().drop("Proposed").sort_values().index.tolist()
    p = tests(full, order[1:])
    columns = [bold(e.loc[b][order].mean().tolist(), f2) for b in ("0-2", "2-8", "8-16", "16-32", "0-32")]
    rows = [
        f"{label(m)} & "
        + " & ".join(c[i] for c in columns)
        + (f" & {(full.Proposed < full[m]).sum()}/16 & {p_text(p[m])}" if i else " & -- & --")
        for i, m in enumerate(order)
    ]
    write(
        "spectra",
        r"Error of the forecast spectrum (dB) at the next recording in the last 20\% of life, 32 bands of 1~kHz, two sensors, 16 bearings.",
        "@{}lccccccc@{}",
        "Method & 0--2 kHz & 2--8 kHz & 8--16 kHz & 16--32 kHz & 0--32 kHz & Wins & $p$",
        rows,
    )


def indicator():
    e = pd.read_csv(RESULTS / "indicator.csv")
    order = ["Proposed"] + e.groupby("method").scatter.mean().drop("Proposed").sort_values().index.tolist()
    mean = e.groupby("method")[["scatter", "slope", "trend", "alarm"]].mean()
    p = tests(e.pivot(index="bearing", columns="method", values="scatter"), order[1:])
    low = [bold(mean[c][order].tolist(), f3 if c == "scatter" else f2) for c in ("scatter", "slope")]
    trend, alarm = bold(mean.trend[order].tolist(), f3, False), bold(mean.alarm[order].tolist(), f1)
    rows = [f"{label(m)} & {low[0][i]} & {p_text(p[m]) if i else '--'} & {low[1][i]} & {trend[i]} & {alarm[i]}" for i, m in enumerate(order)]
    write(
        "indicator",
        r"Health indicator at the reference condition, mean over 16 bearings. Scatter: standard deviation around the running median "
        r"in the last 20\% of life (ln units); slope: mean absolute slope on the logarithmic speed; trend: Spearman correlation with "
        r"time; alarm: time of the first alarm in percent of life. $p$: Holm-corrected Wilcoxon test on the scatter.",
        "@{}lccccc@{}",
        r"Indicator & Scatter & $p$ & Slope & Trend & Alarm (\%)",
        rows,
    )


def bands():
    e = pd.read_csv(RESULTS / "exponents_by_band.csv")
    m = e.groupby("band", sort=False)[["healthy", "damaged", "share_healthy", "share_damaged", "rise_db"]].median()
    rows = []
    for band, r in m.iterrows():
        shares = f"{100 * r.share_healthy:.1f} & {100 * r.share_damaged:.1f}"
        rows.append(f"{band.replace('-', '--')} kHz & {r.healthy:.2f} & {r.damaged:.2f} & {shares} & {r.rise_db:.1f}")
    write(
        "bands",
        r"Speed exponent and power share of four frequency ranges on the Paderborn rig. Medians over eleven bearings and two sensors. "
        r"$q_h$, $q_d$: healthy and damaged stage.",
        "@{}lccccc@{}",
        r" & \multicolumn{2}{c}{Exponent} & \multicolumn{2}{c}{Share (\%)} & Level rise\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
        "\n" + r"Range & $q_h$ & $q_d$ & healthy & damaged & (dB)",
        rows,
        star=False,
    )


def unsw():
    e = pd.read_csv(RESULTS / "unsw_exponents.csv")
    rows = []
    for _, r in e.iterrows():
        q = ["--" if np.isnan(r[f"stage{i}"]) else f2(r[f"stage{i}"]) for i in range(1, 10)]
        rows.append(
            f"Test {r.test[-1]} & {r.direction} & "
            + " & ".join(q)
            + rf" & {r.change:.2f} $\pm$ {r.half_width:.2f} & {p_text(r.p)}"
        )
    write(
        "unswq",
        r"Speed exponent in every stage of the UNSW tests. $\Delta q$: last minus first stage with the half-width of the 95\% interval. "
        r"$p$: one-sided test.",
        "@{}ll" + "c" * 11 + "@{}",
        r" & & \multicolumn{9}{c}{Stage}\\\cmidrule(lr){3-11}"
        "\nTest & Direction & 1 & 2 & 3 & 4 & 5 & 6 & 7 & 8 & 9 & $\\Delta q$ & $p$",
        rows,
    )
    e = pd.read_csv(RESULTS / "unsw_forecasts.csv").pivot(index=["test", "direction"], columns="method", values="mae")
    order = ["Proposed"] + e.mean().drop("Proposed").sort_values().index.tolist()
    columns = [bold(e.loc[i, order].tolist(), f3) for i in e.index] + [bold(e[order].mean().tolist(), f3)]
    rows = [
        f"{label(m)} & "
        + " & ".join(c[i] for c in columns)
        + (f" & {(e.Proposed < e[m]).sum()}/8 & {p_text(wilcoxon(e.Proposed - e[m]).pvalue)}" if i else " & -- & --")
        for i, m in enumerate(order)
    ]
    write(
        "unswf",
        r"Next-recording error on the UNSW tests. H, V: horizontal, vertical. $p$: Wilcoxon test over the eight test--direction pairs.",
        "@{}lccccccccccc@{}",
        "".join(rf" & \multicolumn{{2}}{{c}}{{Test {i}}}" for i in (1, 2, 3, 4))
        + r"\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}"
        + "\nMethod & H & V & H & V & H & V & H & V & Mean & Wins & $p$",
        rows,
    )


def ablation():
    e = pd.read_csv(RESULTS / "ablation.csv")
    full = "Full method (Proposed)"
    names = {
        full: r"\textbf{Full method (Proposed)}",
        "Without exponent states": r"Without exponent states ($\bm d_k=\bm 0$)",
        "Constant exponents": r"Constant exponents ($\sigma_d^2=0$)",
        "Constant level": r"Constant level ($\sigma_\ell^2=0$)",
        "Without healthy law": r"Without healthy law ($\bm\beta=\bm 0$)",
        "Single filter": r"Single filter ($J=1$)",
        "Equal weights": r"Equal weights ($\eta=0$)",
        "Best filter only": r"Best filter only ($\eta\to\infty$)",
        "Without discount": r"Without discount ($\lambda=1$)",
    }
    order = list(dict.fromkeys(e.variant))
    mae = e.pivot(index="bearing", columns="variant", values="mae")
    mean = e.groupby("variant")[["mae", "rmse", "mae20", "brier", "slope"]].mean()
    p, rows = tests(mae, order[1:], full), []
    for v in order:
        m = mean.loc[v]
        first = v == full
        delta = "--" if first else minus(f"{100 * (m.mae / mean.mae[full] - 1):+.1f}")
        tail = "-- & --" if first else f"{(mae[full] < mae[v]).sum()}/16 & {p_text(p[v])}"
        rows.append(
            f"{names.get(v, v)} & {m.mae:.4f} & {delta} & {m.rmse:.4f} & {m.mae20:.4f} & {100 * m.brier:.2f} & {m.slope:.2f} & {tail}"
        )
    write(
        "ablation",
        r"Ablation of the proposed method on 16 bearings. MAE, RMSE: next recording, last 20\% of life; $\Delta$: change of the MAE against "
        r"the full method; MAE$_{20}$: 20 recordings ahead; residual slope: mean absolute slope of the error on the speed step. Wins: "
        r"bearings with a lower MAE of the full method. $p$: Holm-corrected Wilcoxon test.",
        "@{}lcccccccc@{}",
        r"Variant & MAE & $\Delta$ (\%) & RMSE & MAE$_{20}$ & Brier ($\times$100) & Residual slope & Wins & $p$",
        rows,
    )
    return mean.mae[full]


def sweeps(full, fixed):
    s = pd.read_csv(RESULTS / "sweeps.csv")
    r = pd.read_csv(RESULTS / "robustness.csv").groupby(["kind", "value", "method"]).mae.mean()

    def pair(title, heads, values):
        pad = ["" for _ in range(5 - len(heads))]
        return [" & ".join([title] + heads + pad), " & ".join([""] + [f4(v) for v in values] + pad)]

    def setting(title, name, heads):
        t = s[s.setting == name]
        t = t.assign(value=t.value.astype(float)).groupby("value").mae.mean().sort_index()
        return pair(title, heads, t.tolist())

    def disturbance(title, kind, heads):
        pad = ["" for _ in range(5 - len(heads))]
        out = [" & ".join([title] + heads + pad)]
        for name, m, start in ((r"\quad Proposed", "Proposed", full), (r"\quad Fixed", "Fixed correction", fixed)):
            values = [start] + [v for (_, method), v in r.loc[kind].items() if method == m]
            out.append(" & ".join([name] + [f4(v) for v in values] + pad))
        return out

    rows = [r"\multicolumn{6}{@{}l}{\textit{Design settings, MAE of the proposed method}}\\"]
    rows += setting("Filters $J$", "filters", ["4", "9", "15", "35", "90"])
    rows += setting("Healthy recordings $N_h$", "healthy recordings", ["30", "45", "60", "90", "120"])
    rows += setting("Clipping (SD)", "clipping", ["2", "3", "4", "6", "none"])
    rows += setting("Error memory $N$ (Brier)", "error memory (Brier)", ["25", "50", "100", "200", "400"])
    rows += [r"\midrule", r"\multicolumn{6}{@{}l}{\textit{Disturbances, MAE}}\\"]
    rows += disturbance(r"Noise on speed and loads (\%)", "input", ["0", "1", "2", "5", "10"])
    rows += disturbance("Noise on $y_k$ (ln units)", "level", ["0", "0.05", "0.10", "0.20"])
    rows += disturbance("Recordings used: every", "thinning", ["1st", "2nd", "3rd", "4th"])
    write(
        "sweeps",
        r"Sensitivity to design settings and to disturbances (16 bearings, last 20\% of life).",
        "@{}lccccc@{}",
        r"Setting & \multicolumn{5}{c}{Value and result}",
        rows,
        star=False,
        tabcolsep="3pt",
    )


if __name__ == "__main__":
    table = pd.read_csv(RESULTS / "metrics.csv")
    mae = table.pivot(index="bearing", columns="method", values="mae").loc[BEARINGS, METHODS]
    per_bearing(mae)
    metrics(table, mae)
    horizons()
    limits()
    spectra()
    indicator()
    bands()
    unsw()
    sweeps(ablation(), mae["Fixed correction"].mean())
