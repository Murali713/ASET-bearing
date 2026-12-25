"""Compare results/*.csv with the values of the paper in reference_results/*.csv.

Usage: python check_results.py [relative tolerance]   (default 0.02)"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
tolerance = float(sys.argv[1]) if len(sys.argv) > 1 else 0.02
failed = False
for reference in sorted((ROOT / "reference_results").glob("*.csv")):
    path = ROOT / "results" / reference.name
    if not path.exists():
        print(f"{reference.name:32s} not computed")
        continue
    a, b = pd.read_csv(reference), pd.read_csv(path)
    same = a.shape == b.shape and list(a.columns) == list(b.columns)
    difference = 0.0
    if same:
        for c in a.columns:
            if pd.api.types.is_numeric_dtype(a[c]):
                u, v = a[c].to_numpy(float), b[c].to_numpy(float)
                scale = np.nanmean(np.abs(u)) or 1.0
                same &= bool((np.isnan(u) == np.isnan(v)).all())
                difference = max(difference, np.nanmax(np.abs(u - v)) / scale)
            else:
                same &= bool((a[c].fillna("") == b[c].fillna("")).all())
    ok = same and difference <= tolerance
    failed |= not ok
    print(f"{reference.name:32s} {'ok' if ok else 'DIFFERENT'}   largest difference / mean value = {difference:.1e}")
sys.exit(failed)
