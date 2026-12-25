"""UNSW tests: exponent in every stage, test of the change, and next-recording forecasts with unchanged settings (Sections 6.4, 6.12).

Uses data/unsw_levels.csv. With --raw the levels are computed again from the raw files in data/unsw and compared with this file.
"""

import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student
from scipy.stats import wilcoxon

from common import RESULTS

from aset import unsw

table = pd.read_csv(unsw.LEVELS)
if "--raw" in sys.argv:
    again = unsw.raw_levels()
    print(
        "largest relative difference to the raw files:",
        np.abs(again[["H_rms", "V_rms"]] / table[["H_rms", "V_rms"]] - 1).to_numpy().max(),
    )
exponents, errors, candidates = [], [], []
for test, g in table.groupby("test"):
    stage_list = unsw.stages(g)
    ordered = pd.concat(stage_list)
    x = np.log(ordered.hz.to_numpy(float) / 12)
    for column, direction in (("H_rms", "Horizontal"), ("V_rms", "Vertical")):
        q, variance, spread = unsw.stage_exponents(stage_list, column)
        dof, se = 2 * len(q), np.sqrt(2 * variance / spread)
        change = q[-1] - q[0]
        row = dict(
            test=test, direction=direction, change=change, half_width=student.ppf(0.975, dof) * se, p=student.sf(change / se, dof)
        )
        exponents.append({**row, **{f"stage{i + 1}": v for i, v in enumerate(q)}})
        y = np.log(ordered[column].to_numpy())
        for m, p in unsw.proposed_forecasts(x, y).items():
            errors.append(dict(test=test, direction=direction, method=m, mae=np.nanmean(np.abs(p - y))))
        for m, settings in unsw.CANDIDATES.items():
            for v in settings:
                p = unsw.compared_forecast(m, v, x, y)
                candidates.append(dict(test=test, direction=direction, method=m, setting=v, mae=np.nanmean(np.abs(p - y))))
exponents, errors, candidates = pd.DataFrame(exponents), pd.DataFrame(errors), pd.DataFrame(candidates)
# Compared methods: the setting with the lowest mean error on the UNSW tests themselves. This choice favors the compared methods.
candidates["setting"] = candidates.setting.astype(str)
best = candidates.groupby(["method", "setting"]).mae.mean().unstack().idxmin(axis=1)
print("settings of the compared methods:", best.to_dict())
errors = pd.concat([errors, candidates[candidates.setting == candidates.method.map(best)].drop(columns="setting")])
exponents.to_csv(RESULTS / "unsw_exponents.csv", index=False)
errors.to_csv(RESULTS / "unsw_forecasts.csv", index=False)
print(exponents.round(3).to_string())
wide = errors.pivot(index=["test", "direction"], columns="method", values="mae")
print(wide.round(3).to_string(), "\n", wide.mean().round(3).to_string())
print(
    {
        m: (int((wide.Proposed < wide[m]).sum()), round(wilcoxon(wide.Proposed - wide[m]).pvalue, 3))
        for m in wide
        if m != "Proposed"
    }
)
