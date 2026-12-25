"""Feature extraction from the raw run-to-failure files of the Paderborn data set (Zenodo, doi:10.5281/zenodo.10868257).

Usage: python experiments/extract_paderborn.py <bearing> <zip or folder> [<zip or folder> ...]

For every kept snapshot data_<bearing>_M<k>.mat (1.6 s) the script computes the Welch power spectral density of the
sensors A (accHorizRear_A) and C (accHorizFrontal_C) in g^2/Hz (Hann window, 8192 samples, 50 % overlap) at the sampling
rate of the file (128 kHz for B01-B09, 64 kHz from B10) and integrates it in 64 bands of 500 Hz from 0 to 32 kHz.
Every N-th snapshot and the last one are kept (EVERY). The warm-up recordings at 750 r/min without dynamic load are removed.
The result data/extracted/<bearing>.npz is merged by experiments/pack_paderborn.py."""

import io
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import welch

from common import RESULTS

EVERY = dict(B01=1, B02=1, B03=1, B04=1, B05=1, B06=9, B07=5, B08=2, B09=2, B10=3, B11=1, B12=1, B13=13, B14=9, B15=16, B17=2)
CHANNELS = ("accHorizRear_A", "accHorizFrontal_C")
SEGMENT = 8192


def band_powers(mat):
    t = np.ravel(mat["measTime"]).astype(float)
    fs = int(round((len(t) - 1) / (t[-1] - t[0])))
    out = np.zeros((2, 64))
    for c, key in enumerate(CHANNELS):
        x = np.ravel(mat[key]).astype(float) * 10.0  # 0.1 V per g
        x -= x.mean()
        f, p = welch(x, fs=fs, window="hann", nperseg=SEGMENT, noverlap=SEGMENT // 2, detrend="constant", scaling="density")
        for i in range(64):
            m = (f >= 500 * i) & (f < 500 * (i + 1))
            out[c, i] = np.trapezoid(p[m], f[m])
    return out


def files(paths):
    """Yield (name, function that returns the bytes) for all files in the given archives and folders."""
    for path in paths:
        if os.path.isdir(path):
            for root, _, names in os.walk(path):
                for n in names:
                    yield n, (lambda q=os.path.join(root, n): open(q, "rb").read())
        else:
            z = zipfile.ZipFile(path)
            for n in z.namelist():
                if not n.endswith("/"):
                    yield os.path.basename(n), (lambda n=n, z=z: z.read(n))


def main():
    bearing, paths = sys.argv[1], sys.argv[2:]
    snapshots, tables = {}, {}
    for name, read in files(paths):
        m = re.search(rf"data_{bearing}_M(\d+)\.mat$", name)
        if m:
            snapshots[int(m.group(1))] = read
        elif name in (f"{bearing}_operatingConditions.csv", f"{bearing}_meanTemperatures.csv"):
            tables[name] = pd.read_csv(io.BytesIO(read()))
    conditions, temperatures = tables[f"{bearing}_operatingConditions.csv"], tables[f"{bearing}_meanTemperatures.csv"]
    keep = [k for k in sorted(snapshots) if (k - 1) % EVERY[bearing] == 0 or k == max(snapshots)]
    row = conditions.iloc[np.array(keep) - 1]
    warm_up = ((row["setSpeed / rpm"] <= 760) & (row["setDynLoad / N"] <= 1)).to_numpy()
    keep = np.array(keep)[~warm_up]
    row, temp = conditions.iloc[keep - 1], temperatures.iloc[keep - 1]
    power = np.array([band_powers(loadmat(io.BytesIO(snapshots[k]()))) for k in keep])
    out = RESULTS.parent / "data" / "extracted"
    out.mkdir(exist_ok=True)
    np.savez_compressed(
        out / f"{bearing}.npz",
        power500=power,
        speed=row["meanAbs_speed / rpm"],
        static_load=row["meanAbs_statLoad / N"],
        dynamic_load=row["peak_dynLoad / N"],
        temperature=temp.iloc[:, 1],
        measurement=keep,
    )
    print(bearing, len(keep), "recordings")


if __name__ == "__main__":
    main()
