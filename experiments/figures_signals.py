"""Raw signals and envelope spectra of the UNSW tests. Requires the raw files in data/unsw (see README)."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import stft

from style import COLOR, colorbar, save, title

from aset import unsw

FS = unsw.FS


def wavelet(x, frequencies, cycles=8.0):
    """Magnitude of the Morlet wavelet transform."""
    spectrum = np.fft.fft(x)
    omega = 2 * np.pi * np.fft.fftfreq(len(x), 1 / FS)
    out = []
    for f in frequencies:
        window = np.exp(-0.5 * (cycles * omega / (2 * np.pi * f) - cycles) ** 2) * (omega > 0) * 2
        out.append(np.abs(np.fft.ifft(spectrum * window)))
    return np.array(out)


def raw_signals():
    """Waveform, STFT and wavelet transform of Test 2 in the first and the last stage."""
    fig = plt.figure(figsize=(7.2, 6.1))
    grid = fig.add_gridspec(3, 4, height_ratios=(0.62, 1, 1), hspace=0.5, wspace=0.27)
    start, length = FS, int(0.4 * FS)
    for j, (hz, stage) in enumerate(((6, 0), (6, -1), (20, 0), (20, -1))):
        x = unsw.read(unsw.raw_files("Test2", hz)[stage][3], "H")
        part = x[start : start + length]
        top, middle, bottom = (fig.add_subplot(grid[r, j]) for r in range(3))

        limit, ticks = (1.05, (-0.5, 0, 0.5)) if hz == 6 else (17, (-10, 0, 10))
        top.plot(np.arange(length) / FS * 1000, part, color=COLOR["red" if stage else "blue"], lw=0.35, rasterized=True)
        top.set(xlim=(0, 400), ylim=(-limit, limit), xticks=(0, 200, 400), yticks=ticks)
        title(top, f"({'abcd'[j]}) {'Last' if stage else 'First'} stage")
        top.text(0.97, 0.95, f"{hz} Hz", transform=top.transAxes, ha="right", va="top")

        f, t, s = stft(part, FS, nperseg=256, noverlap=224)
        level = 20 * np.log10(np.abs(s) + 1e-6)
        im1 = middle.pcolormesh(t * 1000, f / 1000, level, cmap="turbo", vmin=-55, vmax=-2, shading="auto", rasterized=True)
        middle.set(xlim=(0, 400), ylim=(0, 25), xticks=(0, 200, 400))
        title(middle, f"({'efgh'[j]}) STFT")

        # 30 ms around the strongest impact of the first 0.5 s
        impact = start + np.argmax(uniform_filter1d(np.abs(x[start : start + FS // 2]), 50))
        n, margin = int(0.030 * FS), 2000
        frequencies = np.geomspace(600, 24000, 90)
        w = wavelet(x[impact - n // 3 - margin : impact + 2 * n // 3 + margin], frequencies)[:, margin:-margin]
        level = 20 * np.log10(w + 1e-4)
        time = np.arange(w.shape[1]) / FS * 1000
        im2 = bottom.pcolormesh(
            time, frequencies / 1000, level, cmap="inferno", vmin=-30, vmax=16, shading="auto", rasterized=True
        )
        bottom.set_yscale("log")
        bottom.minorticks_off()
        bottom.set(xticks=(0, 10, 20), xlim=(0, 30), yticks=(1, 3, 10, 20))
        bottom.set_yticklabels(("1", "3", "10", "20"))
        title(bottom, f"({'ijkl'[j]}) Wavelet")

        for ax, label in ((top, "$a$ (g)"), (middle, "kHz"), (bottom, "kHz")):
            ax.set_xlabel("Time (ms)", labelpad=1)
            if j == 0:
                ax.set_ylabel(label)
            elif not (ax is top and j == 2):
                ax.set_yticklabels(())
    colorbar(fig, im1, middle, (-50, -30, -10), "dB")
    colorbar(fig, im2, bottom, (-20, 0), "dB")
    save(fig, "fig06_rawtf")


def envelope_spectra():
    """Envelope order spectra at 15 Hz in every stage, relative to the median of each spectrum."""
    fine = np.arange(0, 25, 0.02)
    width = 6
    bins = len(fine) // width
    order = fine[: bins * width].reshape(-1, width).mean(axis=1)
    shown = (order > 0.4) & (order < 13)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3), gridspec_kw=dict(wspace=0.17))
    for j, ax in enumerate(axes):
        rows = []
        for _, _, hz, path in unsw.raw_files(f"Test{j + 1}", 15):
            e = unsw.envelope_order_spectrum(path, hz, fine)[: bins * width].reshape(-1, width).max(axis=1)[shown]
            rows.append(20 * np.log10(e))
        z = np.array(rows)
        z -= np.median(z, axis=1, keepdims=True)
        n = len(z)
        image = ax.pcolormesh(
            order[shown], np.arange(1, n + 1), z, cmap="turbo", shading="nearest", vmin=-3, vmax=25, rasterized=True
        )
        defect = (3.6, 7.2, 10.8) if j < 3 else (5.4, 10.8)
        ax.plot(defect, [n + 0.82] * len(defect), "v", color=COLOR["red"], ms=6, clip_on=False)
        ax.set(xlabel="Order", xticks=(0, 4, 8, 12), xlim=(0.4, 13), ylim=(0.5, n + 0.5), yticks=range(1, n + 1, 2))
        title(ax, f"({'abcd'[j]}) Test {j + 1}", pad=13)
    axes[0].set_ylabel("Stage")
    colorbar(fig, image, axes[3], (0, 10, 20), "dB")
    save(fig, "fig07_envelope")


def level_changes():
    """Values quoted in the text: increase of the RMS level and of the band power in Test 2."""
    for hz in (6, 20):
        files = unsw.raw_files("Test2", hz)
        first, last = files[0][3], files[-1][3]
        ratio = unsw.read(last, "H").std() / unsw.read(first, "H").std()
        (f, p0), (_, p1) = unsw.spectrum(first), unsw.spectrum(last)
        bands = {}
        for lo, hi in ((0, 3), (3, 10), (10, 25)):
            m = (f >= 1000 * lo) & (f < 1000 * hi)
            bands[f"{lo}-{hi} kHz"] = round(float(10 * np.log10(p1[m].sum() / p0[m].sum())), 1)
        print(f"Test 2, {hz} Hz: RMS ratio {ratio:.2f}, increase in dB {bands}")


if __name__ == "__main__":
    if not unsw.raw_files():
        raise SystemExit("Raw UNSW files not found in data/unsw; see README.")
    level_changes()
    raw_signals()
    envelope_spectra()
