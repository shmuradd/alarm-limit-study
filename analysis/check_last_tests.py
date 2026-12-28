"""Two calculations of the supplement from the stored results. Run from the top folder: python analysis/check_last_tests.py
S6  number of the 50 simulated combinations that reach 90% reliable limits after 1, 7 and 14 days, for other tolerances
S4  passed checks only: limit left unchanged against limit set again from the whole record, in points, 95% interval over turbines (not planned beforehand)
"""
import numpy as np, pandas as pd

tep, pipe = pd.read_csv("runs/detectors/partB.csv"), pd.read_csv("pipeline/results/partB.csv")
pipe = pipe[pipe.detector != "perfect"]
for tol in (.015, .02, .03, .05):
    S = [x[x.hours.isin([24, 168, 336])].assign(ok=lambda v: v.false_alarm <= tol).groupby(["detector", "mode", "hours"]).ok.mean() for x in (tep, pipe)]
    S = pd.concat(S, keys=["Tennessee Eastman", "pipeline"])
    print(f"S6  tolerance {tol:.1%}: of {len(S) // 3} combinations", [int((S.xs(h, level="hours") >= .9 - 1e-9).sum()) for h in (24, 168, 336)])

A = pd.read_csv("runs/checked/checked.csv"); A = A[A.detector == "first study"]; g = np.random.default_rng(6)
for (data, days), d in A[A.days.isin([14, 28])].groupby(["data", "days"]):
    G = [np.c_[x.check <= .02, x.checked <= .02, x.whole <= .02].astype(float) for _, x in d.groupby("turbine")]
    gain = lambda q: 100 * (q[q[:, 0] == 1, 1].mean() - q[q[:, 0] == 1, 2].mean())
    b = [gain(np.concatenate([G[i] for i in g.integers(0, len(G), len(G))])) for _ in range(2000)]
    print(f"S4  {data} {days} days: {gain(np.concatenate(G)):.1f}", np.percentile(b, [2.5, 97.5]).round(1))
