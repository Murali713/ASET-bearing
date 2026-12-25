"""Computing time of the proposed method per recording and sensor on one processor core."""

import time

from common import BEARINGS, load_paderborn

from aset.method import ASET

data = load_paderborn()
start = time.perf_counter()
for b in BEARINGS:
    ASET().fit(data[b].conditions, data[b].level).forecast(1)
elapsed = time.perf_counter() - start
print(f"{1000 * elapsed / (2 * sum(len(data[b]) for b in BEARINGS)):.3f} ms per recording and sensor")
