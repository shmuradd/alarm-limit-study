#!/usr/bin/env python3
"""MANY REAL MACHINES: 36 wind turbines, 95 recordings (CARE to Compare). Written 25 December 2026 after seeing only the file structure
(rows, dates, turbine numbers, status counts), before any sensor value was looked at and before any detector was run.

Data: only the training part of each recording (the reported fault is in the other part) and only status 0 (normal operation), 10-minute averages.
Time is counted in normal operating hours. Sensors: all *_avg columns except angles and counters, with real variation in the first 60 days.
Residuals: every sensor predicted by ridge regression from the others, fitted on the first 60 days (8640 rows), divided by its spread there.
Evaluation: later rows. From 10 random starting points per recording, sensor means and the limit (99% quantile) are set from H hours; the test is the next 672 h.
Detectors: largest standardised residual after an EWMA with weight 1 (no memory), 0.5, 0.2, 0.1, 0.05, 0.02.
Averages: recordings within a turbine first, then turbines. Intervals: 95% bootstrap over turbines.
PREDICTIONS (stored before the download)
  W1  weight 1, 24 h: mean false alarms at least 3% (target 1%)
  W2  weight 1, 336 h: fewer than 90% of cases have false alarms of 2% or less
  W3  W1 also holds for each of the three farms
  W4  24 h: weight 0.05 gives more false alarms than weight 1 in at least 80% of turbines
Main message CONFIRMED if W1, W2 and W3 hold. Memory cost CONFIRMED if W4 holds. INCOMPLETE if fewer than 90 recordings or 36 turbines can be used.
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import argparse, re, time, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
from scipy.signal import lfilter

ROOT = os.environ.get("KF_ROOT", "."); PER_H = 6; FIT = 60 * 24 * PER_H; HOURS = [24, 96, 168, 336, 672, 1344]; TEST = 672 * PER_H; WEIGHTS = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02]


def limit(x): x = np.sort(x); return x[min(len(x), int(np.ceil((len(x) + 1) * 0.99))) - 1]


def skipped(z, farm):
    """Angles and counters, from the publisher's own sensor list."""
    n = next(n for n in z.namelist() if f"Wind Farm {farm}/" in n and n.endswith("feature_description.csv"))
    d = pd.read_csv(z.open(n), sep=";", encoding="latin-1"); need = {"sensor_name", "is_angle", "is_counter"}
    if not need <= set(d.columns): raise SystemExit(f"STOP: unexpected sensor list, columns {list(d.columns)}. Send this to Claude.")
    yes = lambda c: d[c].astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"]); return set(d["sensor_name"][yes("is_angle") | yes("is_counter")])


def one(path, name, skip, draws):
    farm, num = re.search(r"Wind Farm (\w)/datasets/(\d+)\.csv", name).groups(); z = zipfile.ZipFile(path); head = pd.read_csv(z.open(name), sep=";", nrows=0).columns
    cols = [c for c in head if c.endswith("_avg") and c[:-4] not in skip]; meta = ["asset_id", "train_test", "status_type_id"]
    d = pd.read_csv(z.open(name), sep=";", usecols=meta + cols, dtype={c: "float32" for c in cols}); turbine = f"{farm}{d['asset_id'].iloc[0]}"
    d = d[(d["train_test"] == "train") & (d["status_type_id"] == 0)][cols]; a = d.iloc[:FIT]
    keep = [c for c in cols if a[c].isna().mean() < 0.05 and a[c].nunique() >= 50 and a[c].std() > 1e-6]; X = d[keep].ffill().bfill().to_numpy(float); info = dict(farm=farm, turbine=turbine, recording=int(num))
    Z = (X - X[:FIT].mean(0)) / X[:FIT].std(0); P = np.linalg.inv(Z[:FIT].T @ Z[:FIT] / FIT + 1e-3 * np.eye(len(keep))); F = Z @ (P / np.diag(P)); F = F / np.maximum(F[:FIT].std(0), 0.01); F = F[FIT:]
    last = len(F) - HOURS[-1] * PER_H - TEST
    if last < 500 or len(keep) < 5: return info, None, len(keep), len(F)
    r = np.random.default_rng([20261230, ord(farm), int(num)]); out = []
    for k, s in enumerate(r.integers(0, last, draws)):
        G = F[s:s + HOURS[-1] * PER_H + TEST]; pick = r.integers(0, len(G), 144); t = np.arange(1, len(G) + 1)[:, None]
        for w in WEIGHTS:
            E = G if w == 1 else lfilter([w], [1, w - 1], G, axis=0); g = 1 - (1 - w) ** t
            def score(m, n): return np.abs(E[:n] - m * g[:n]).max(1)
            S = score(G.mean(0), len(G)); n0 = HOURS[-1] * PER_H; b = dict(info, weight=w, draw=k)
            out += [dict(b, kind=v, hours=24, false_alarm=(S[n0:] > limit(x)).mean()) for v, x in dict(one_day=S[:144], random=S[pick]).items()]
            for H in HOURS: h = H * PER_H; S = score(G[:h].mean(0), h + TEST); out.append(dict(b, kind="main", hours=H, false_alarm=(S[h:] > limit(S[:h])).mean()))
    return info, out, len(keep), len(F)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--zip", default=f"{ROOT}/data/raw/care/care.zip"); ap.add_argument("--out", default=f"{ROOT}/runs/wind"); ap.add_argument("--draws", type=int, default=10); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); z = zipfile.ZipFile(a.zip); names = sorted(n for n in z.namelist() if "/datasets/" in n and n.endswith(".csv")); skip = {f: skipped(z, f) for f in "ABC"}; rows, used = [], []
    print(f"{len(names)} recordings | angles and counters left out: " + ", ".join(f"{f} {len(s)}" for f, s in skip.items()), flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = {ex.submit(one, a.zip, n, skip[n.split("Wind Farm ")[1][0]], a.draws): n for n in names}
        for i, j in enumerate(as_completed(jobs), 1):
            try: info, out, k, n = j.result()
            except Exception as e: print(f"{i}/{len(names)} PROBLEM {jobs[j][-22:]}: {type(e).__name__} {e}", flush=True); continue
            print(f"{i}/{len(names)} turbine {info['turbine']} recording {info['recording']}: {k} sensors, {n/PER_H:.0f} h{'' if out else '  NOT USED'}  {time.time()-t0:.0f} s", flush=True)
            if out: rows += out; used.append(info)
    d = pd.DataFrame(rows).sort_values(["farm", "recording", "draw"], kind="stable"); d["ok"] = d["false_alarm"] <= 0.02; d.to_csv(f"{a.out}/draws.csv", index=False)
    T = d.groupby(["kind", "farm", "turbine", "recording", "weight", "hours"])[["false_alarm", "ok"]].mean().groupby(["kind", "farm", "turbine", "weight", "hours"]).mean(); M = T.loc["main"]; M.to_csv(f"{a.out}/turbines.csv")
    f, o, q = [M[c].unstack("hours").groupby("weight").agg(h).sort_index(ascending=False) for c, h in (("false_alarm", "mean"), ("ok", "mean"), ("false_alarm", "median"))]; g = np.random.default_rng(1)
    def ci(x): x = np.asarray(x, float); return "[{:.1f}, {:.1f}]".format(*100 * np.quantile(x[g.integers(0, len(x), (5000, len(x)))].mean(1), [0.025, 0.975]))
    x1, x2 = M["false_alarm"].xs((1.0, 24), level=("weight", "hours")), M["ok"].xs((1.0, 336), level=("weight", "hours")); x4 = M["false_alarm"].xs((0.05, 24), level=("weight", "hours")) > x1; F = x1.groupby("farm").mean(); nt = len(x1)
    R = [x1.mean() >= 0.03, x2.mean() < 0.9, len(F) == 3 and (F >= 0.03).all(), x4.mean() >= 0.8]; y = ["NO", "yes"]; full = len(used) >= 90 and nt == 36; s = lambda v: v.round(3).to_string(); verdict = lambda c: "INCOMPLETE" if not full else "CONFIRMED" if c else "NOT CONFIRMED"
    side = T.drop("main")["false_alarm"].groupby(["weight", "kind"]).mean().unstack().sort_index(ascending=False); farms = pd.concat({k: M[c].xs(1.0, level="weight").unstack("hours").groupby("farm").mean() for k, c in (("false alarms", "false_alarm"), ("reliable", "ok"))})
    txt = "\n".join([f"used {len(used)} recordings, {nt} turbines", "", "FALSE ALARMS in the next 672 h, by hours of normal data (mean over turbines, target 0.01)", s(f), "", "the same, MEDIAN over turbines", s(q), "", "SHARE OF CASES WITH FALSE ALARMS <= 2%", s(o), "", "BY FARM, no memory", s(farms), "",
        "FALSE ALARMS from 144 scores (means known)", s(side), "", f"W1 {y[int(R[0])]}   false alarms, no memory, 24 h: {100*x1.mean():.1f}% {ci(x1)}", f"W2 {y[int(R[1])]}   reliable limits, no memory, 336 h: {100*x2.mean():.0f}% {ci(x2)}", f"W3 {y[int(R[2])]}   by farm: " + ", ".join(f"{k} {100*v:.1f}%" for k, v in F.items()),
        f"W4 {y[int(R[3])]}   turbines where memory costs more: {int(x4.sum())} of {nt}", "", "MAIN MESSAGE: " + verdict(all(R[:3])), "MEMORY COST: " + verdict(R[3]), f"total time {(time.time()-t0)/60:.1f} min"])
    open(a.out + "/summary.txt", "w").write(txt); print("\n" + txt)


if __name__ == "__main__":
    main()
