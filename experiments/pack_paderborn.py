"""Merge data/extracted/*.npz into data/paderborn_bands.npz."""

import numpy as np

from common import BEARINGS, RESULTS

folder = RESULTS.parent / "data"
merged = {}
for b in BEARINGS:
    with np.load(folder / "extracted" / f"{b}.npz") as f:
        merged.update({f"{b}_{k}": f[k] for k in f.files})
np.savez_compressed(folder / "paderborn_bands.npz", **merged)
