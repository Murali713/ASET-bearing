# ASET: adaptive speed-exponent tracking for rolling bearings

Code and processed data of the article *Damage-dependent speed sensitivity of rolling bearing vibration and its online
tracking under varying speed and load*.

The vibration level of a bearing rises with speed. The slope of this relation on logarithmic scales, the speed exponent,
changes when the bearing is damaged. ASET tracks the level, the speed exponent and the load exponents with a bank of Kalman
filters that are weighted online by their past forecast errors. It forecasts the vibration level, the spectrum and the
probability of exceeding a vibration limit at a planned speed and load. The method is initialized with healthy recordings of
the monitored bearing.

## Installation

```
git clone https://github.com/Murali713/ASET-bearing.git
cd ASET-bearing
pip install -r requirements.txt      # Python 3.12 or later
```

## Quick start

```
python example.py          # forecast for one bearing, a few seconds
python -m pytest           # unit tests, including a test that no forecast uses future recordings
```

```python
from aset.method import ASET

model = ASET().fit(x, y)               # x: ln(speed, static load, dynamic load) / reference, y: ln(RMS) per sensor
forecast = model.forecast(horizon=1)   # forecast[k] uses recordings up to k-1 and the condition of recording k
exponent = model.speed_exponent()
```

## Reproduction of the paper

```
python run_all.py --fast   # all results; the supplied forecasts of the two networks are used
python run_all.py          # all results, training of the networks included
python check_results.py    # comparison of results/ with the values of the paper in reference_results/
```

| Script in `experiments/` | Result in the paper |
|---|---|
| `exponents.py`, `decomposition.py` | exponents of the healthy and damaged stage, band-wise exponents and their contributions |
| `unsw.py` | exponents and forecasts of the UNSW tests |
| `forecast.py` | forecasts of the proposed method and ten compared methods, 1, 20 and 100 recordings ahead |
| `networks.py` | forecasts of the GRU and the transformer, three seeds |
| `ablation.py`, `robustness.py` | ablation, sensitivity and robustness |
| `theory.py` | verification of Eqs. (5) and (6), of Proposition 2 and of Theorem 1 |
| `metrics.py` | accuracy metrics, limit forecasts, ranks and tests |
| `spectrum.py` | forecast of the spectrum |
| `indicator.py` | health indicator at the reference condition |
| `run_time.py` | computing time |
| `tables.py` | LaTeX tables in `results/tables/` |
| `figures_exponents.py`, `figures_results.py`, `figures_signals.py` | figures in `figures/` |

The drawings of the concept, of the method and of the test rig contain no computed results and are not part of the scripts.
The figures use the font Liberation Serif; Matplotlib uses a substitute if it is not installed.

## Structure

```
aset/            method.py      proposed method (modules M1-M4)
                 baselines.py   compared methods without training bearings
                 learned.py     gradient boosting, GRU and transformer
                 exponents.py   measurement of the speed exponent
                 evaluation.py  error measures and statistical tests
                 data.py        Paderborn data, groups of bearings
                 unsw.py        UNSW data
experiments/     one script per experiment
data/            processed data
docs/            hypothesis for the UNSW tests, written before the data files were opened
reference_results/   result files of the paper
tests/           unit tests
```

## Comparison protocol

* All methods receive the same recordings, forecast origin and error measure.
* The forecast of recording *k + h* uses the levels up to recording *k* and the speed and loads of recording *k + h*.
* The settings of every compared method are selected separately for each test bearing and horizon, on the ten selection bearings
  without the test bearing. `results/selected_settings.csv` lists the selected values.
* On the UNSW tests, the proposed method keeps its settings. The compared methods use the setting with the lowest error on these
  tests, which favors them.
* The learned methods are trained on the same bearings. The test bearing is never part of the training data.
* The settings of the proposed method are identical for all bearings and horizons. They were selected on ten bearings. The other
  six bearings (B01, B05, B12, B14, B15, B17) were not used for this selection.
* The compared methods are implementations of published approaches for this forecasting task, not the original programs of the
  respective authors.
* Random seeds are fixed. Small differences can occur with other library versions; `check_results.py` reports them.

## Data

* `data/paderborn_bands.npz`: band powers (64 bands of 500 Hz, two sensors), speed, loads and temperature of 16 bearings. Derived
  from O. K. Aimiyekagbon, *Run-to-failure data set of ball bearings subjected to time-varying load and speed conditions*, Zenodo,
  doi:10.5281/zenodo.10868257, CC BY 4.0. Changes: band powers instead of signals, warm-up recordings removed, long tests thinned.
  To compute the file from the raw data: `python experiments/extract_paderborn.py <bearing> <zip or folder> ...` for every
  bearing, then `python experiments/pack_paderborn.py`.
* `data/unsw_levels.csv`: RMS levels of the four UNSW tests. Derived from H. Zhang et al., *Bearing run-to-failure datasets of UNSW*, Mendeley Data,
  doi:10.17632/h4df4mgrfb.3, CC BY 4.0. The raw files are needed only for `figures_signals.py`; see `data/unsw/README.md`.

## License

The code is available under the MIT License. The processed data in `data/` are subject to CC BY 4.0.
