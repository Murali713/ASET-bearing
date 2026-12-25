"""Run all experiments of the paper in the required order.

python run_all.py           complete run, networks included (about 4 h)
python run_all.py --fast    without training of the networks; the supplied network forecasts are used (about 25 min)"""

import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
(ROOT / "results").mkdir(exist_ok=True)
steps = [
    "exponents",
    "decomposition",
    "unsw",
    "forecast",
    "networks",
    "ablation",
    "robustness",
    "theory",
    "metrics",
    "spectrum",
    "indicator",
    "run_time",
]
steps += ["tables", "figures_exponents", "figures_results"]
if any((ROOT / "data" / "unsw").glob("Test*/*.mat")):
    steps.append("figures_signals")
if "--fast" in sys.argv:
    steps.remove("networks")
    for name in ("forecasts_networks.csv", "forecasts_networks.npz"):
        shutil.copy(ROOT / "reference_results" / name, ROOT / "results" / name)
for step in steps:
    start = time.time()
    print(f"== {step}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "experiments" / f"{step}.py")], check=True)
    print(f"== {step}: {time.time() - start:.0f} s", flush=True)
subprocess.run([sys.executable, str(ROOT / "check_results.py")], check=True)
