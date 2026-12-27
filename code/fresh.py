#!/usr/bin/env python3
"""CONFIRMATION ON FRESH DATA: 20 wind turbines never used before (Kelmarsh 6, Penmanshiel 14). Written 25 December 2026 after seeing only the file
structure (files, columns, rows, share of empty cells), before any signal value was looked at. Predictions F1 to F4 were stored before the download.

Data: 2017 to 2022. 2016 is a part year; 2023 and 2024 are left out because their files repeat every time stamp many times. Ten-minute averages.
Signals: the measured quantities listed in PHYS (no angles, counters, or values computed by the operator), kept for a turbine if at least 80% filled in every year.
Normal operation: power above 20 kW and no 'Stop' entry in the status log; rows with a missing signal are dropped. Days are operating days (144 rows).
Detector of the first study: each signal from the others (ridge), fitted on the first 60 days, largest residual, no memory, means taken from the record.
At 40 random moments per turbine the limit is set from the LAST H days and tested on the next 28 days, so all H share the same test period.
Hold-out check: limit from the first half of the record, passed if at most 2% of the second half exceeds it. Reliable: at most 2% false alarms in the test.
  F1  1 day: mean false alarms at least 3%                       F2  14 days: fewer than 90% of limits reliable
  F3  14 AND 28 days: AUC of the check below 0.70, and fewer than 80% of the limits that pass are reliable
  F4a 365 days: reliable share at least 10 points above 56 days  F4b 365 days: still below 90%
REPLICATED if F1 and F2 hold. HOLD-OUT CHECK UNRELIABLE if F3 holds. F4a and F4b are judged one by one. INCOMPLETE with fewer than 16 turbines.
Averages over turbines; 95% intervals by bootstrap over turbines. For information: 20 best predicted signals with kept means after a 180-day fit.
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import argparse, csv, glob, io, re, time, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
ROOT = os.environ.get("KF_ROOT", "."); DAY = 144; TEST = 28 * DAY; DAYS = [1, 7, 14, 28, 56, 112, 182, 365]; YEARS = range(2017, 2023); DET = ["first study", "20 best, kept means"]
PHYS = """Wind speed (m/s)|Power (kW)|Reactive power (kvar)|Power factor (cosphi)|Front bearing temperature (°C)|Rear bearing temperature (°C)|Stator temperature 1 (°C)|Nacelle ambient temperature (°C)|Nacelle temperature (°C)|Transformer temperature (°C)|Gear oil inlet temperature (°C)|Generator bearing rear temperature (°C)|Generator bearing front temperature (°C)|Gear oil temperature (°C)|Temp. top box (°C)|Hub temperature (°C)|Ambient temperature (converter) (°C)|Rotor bearing temp (°C)|Transformer cell temperature (°C)|Temperature motor axis 1 (°C)|Temperature motor axis 2 (°C)|Temperature motor axis 3 (°C)|CPU temperature (°C)|Voltage L1 / U (V)|Voltage L2 / V (V)|Voltage L3 / W (V)|Grid voltage (V)|Current L1 / U (A)|Current L2 / V (A)|Current L3 / W (A)|Grid current (A)|Motor current axis 1 (A)|Motor current axis 2 (A)|Motor current axis 3 (A)|Rotor speed (RPM)|Generator RPM (RPM)|Gearbox speed (RPM)|Gear oil inlet pressure (bar)|Gear oil pump pressure (bar)|Grid frequency (Hz)|Apparent power (kVA)|Drive train acceleration (mm/ss)|Tower Acceleration X (mm/ss)|Tower Acceleration y (mm/ss)""".split("|")


def limit(x): x = np.sort(x); return x[min(len(x), int(np.ceil((len(x) + 1) * 0.99))) - 1]


def head(z, name, key):
    with z.open(name) as f:
        for i, l in enumerate(f):
            t = l.decode("utf-8-sig", "replace").strip().lstrip("# ")
            if t.startswith(key): return i, next(csv.reader([t]))
            if i > 60: break
    raise ValueError(f"no line starting with '{key}' in {name}")


def load(files, status):
    parts, fill = [], []
    for path, name in files:
        z = zipfile.ZipFile(path); i, cols = head(z, name, "Date and time"); use = {cols.index(c): c for c in ["Date and time"] + PHYS if c in cols}
        d = pd.read_csv(z.open(name), skiprows=i + 1, header=None, usecols=list(use), na_values=["NaN", ""], low_memory=False).rename(columns=use); d["Date and time"] = pd.to_datetime(d["Date and time"]); d = d.drop_duplicates("Date and time").set_index("Date and time").apply(pd.to_numeric, errors="coerce").reindex(columns=PHYS); parts.append(d.astype("float32")); fill.append(d.notna().mean())
    d = pd.concat(parts).sort_index(); keep = [c for c in PHYS if min(f[c] for f in fill) >= 0.8]; stop = np.zeros(len(d), bool); n = 0
    for path, name in status:
        z = zipfile.ZipFile(path); i, cols = head(z, name, "Timestamp start"); s = pd.read_csv(z.open(name), skiprows=i + 1, header=None, dtype=str); s = s.iloc[:, :len(cols)].set_axis(cols[:s.shape[1]], axis=1); s = s[s["Status"].str.strip().str.lower() == "stop"]; a, b = pd.to_datetime(s["Timestamp start"], errors="coerce"), pd.to_datetime(s["Timestamp end"], errors="coerce"); ok = a.notna() & b.notna(); n += int(ok.sum())
        for u, v in zip(d.index.searchsorted(a[ok] - pd.Timedelta("10min"), side="right"), d.index.searchsorted(b[ok], side="right")): stop[u:v] = True
    q = d[keep]; return q[(d["Power (kW)"] > 20).to_numpy() & ~stop & q.notna().all(axis=1).to_numpy()], n, len(d)


def one(tag, files, status, cache, draws):
    p = os.path.join(cache, tag + ".pkl")
    if os.path.exists(p): d, n, N = pd.read_pickle(p)
    else: d, n, N = load(files, status); pd.to_pickle((d, n, N), p)
    F0, F1 = 60 * DAY, 180 * DAY; a = d.iloc[:F0]; cols = [c for c in d.columns if a[c].nunique() >= 50 and a[c].std() > 1e-6]; X = d[cols].to_numpy(float); info = dict(farm=tag[0], turbine=tag, signals=len(cols), days=len(X) / DAY, stops=n, share=len(X) / max(N, 1))
    def fit(k): m, s = X[:k].mean(0), X[:k].std(0) + 1e-9; Z = (X - m) / s; P = np.linalg.inv(Z[:k].T @ Z[:k] / k + 1e-3 * np.eye(len(cols))); R = Z @ (P / np.diag(P)); return R, Z
    lo, hi = F1 + 365 * DAY, len(X) - TEST
    if hi - lo < 100 * DAY or len(cols) < 8: return info, None
    R, _ = fit(F0); A = (R - R[:F0].mean(0)) / np.maximum(R[:F0].std(0), 0.01); k = F1 * 4 // 5; R, Z = fit(k); top = np.argsort((R[k:F1] ** 2).mean(0) / np.maximum(Z[k:F1].var(0), 1e-12))[:20]; R, _ = fit(F1); B = ((R - R[:F1].mean(0)) / np.maximum(R[:F1].std(0), 0.01))[:, top]; out = []
    for w, e in enumerate(np.random.default_rng([20270102, ord(tag[0]), int(tag[1:])]).integers(lo, hi, draws)):
        for det, F, new in ((DET[0], A, True), (DET[1], B, False)):
            sc = lambda a, b, c, q: np.abs(F[c:q] - (F[a:b].mean(0) if new else 0)).max(1)
            for D in DAYS: s, h = e - D * DAY, e - D * DAY // 2; x = limit(sc(s, e, s, e)); out.append(dict(info, detector=det, draw=w, H=D, false_alarm=(sc(s, e, e, e + TEST) > x).mean(), check=(sc(s, h, h, e) > limit(sc(s, h, s, h))).mean()))
    return info, out


def auc(v, ok):
    v, ok = np.asarray(v), np.asarray(ok); a, b = v[ok], v[~ok]
    if min(len(a), len(b)) < 5: return np.nan
    r = pd.Series(np.r_[b, a]).rank().to_numpy(); return (r[:len(b)].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=f"{ROOT}/data/raw/farms"); ap.add_argument("--cache", default=f"{ROOT}/data/farms_cache"); ap.add_argument("--out", default=f"{ROOT}/runs/fresh"); ap.add_argument("--draws", type=int, default=40); ap.add_argument("--workers", type=int, default=5); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.cache, exist_ok=True); t0 = time.time(); J = {}
    for p in sorted(glob.glob(a.data + "/*_SCADA_*.zip")):
        for n in zipfile.ZipFile(p).namelist():
            m = re.search(r"(Turbine_Data|Status)_(Kelmarsh|Penmanshiel)_(\d+)_(\d{4})-", n)
            if m and n.endswith(".csv") and int(m[4]) in YEARS: J.setdefault(f"{m[2][0]}{int(m[3]):02d}", ([], []))[m[1] == "Status"].append((p, n))
    print(f"{len(J)} turbines", flush=True); rows, used = [], 0
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = {ex.submit(one, t, f, s, a.cache, a.draws): t for t, (f, s) in J.items()}
        for j in as_completed(jobs):
            try: info, out = j.result()
            except Exception as e: print(f"PROBLEM {jobs[j]}: {type(e).__name__} {e}", flush=True); continue
            print(f"{info['turbine']}: {info['signals']} signals, {info['days']:.0f} operating days, {100*info['share']:.0f}% of rows used, {info['stops']} stops{'' if out else '  NOT USED'}  {time.time()-t0:.0f} s", flush=True)
            if out: rows += out; used += 1
    if not rows: raise SystemExit("STOP: nothing could be used. Send this to Claude.")
    A = pd.DataFrame(rows).sort_values(["turbine", "draw"], kind="stable"); A["ok"] = A["false_alarm"] <= 0.02; A["passed"] = A["check"] <= 0.02; A.to_csv(a.out + "/draws.csv", index=False); g = np.random.default_rng(4); tab = []
    for det in DET:
        for D in DAYS:
            d = A[(A["detector"] == det) & (A["H"] == D)]; G = [x for _, x in d.groupby("turbine")]; I = [pd.concat([G[i] for i in g.integers(0, len(G), len(G))]) for _ in range(500)]; pr = lambda q: 100 * q["ok"][q["passed"]].mean() if q["passed"].any() else np.nan; ci = lambda f: "[{:.2f}, {:.2f}]".format(*np.nanquantile([f(x) for x in I], [.025, .975])); u = lambda q: auc(q["check"], q["ok"])
            tab.append(dict(detector=det, days=D, false_alarms=100 * d["false_alarm"].mean(), median_fa=100 * d["false_alarm"].median(), reliable=100 * d["ok"].mean(), rel_ci=ci(lambda q: 100 * q["ok"].mean()), passed=100 * d["passed"].mean(), rel_if_passed=pr(d), pass_ci=ci(pr), rel_if_failed=100 * d["ok"][~d["passed"]].mean(), AUC=u(d), AUC_ci=ci(u), rel_K=100 * d["ok"][d["farm"] == "K"].mean(), rel_P=100 * d["ok"][d["farm"] == "P"].mean()))
    T = pd.DataFrame(tab).set_index(["detector", "days"]); q = T.loc[DET[0]]; auc_bad = lambda D: not q.loc[D, "AUC"] >= 0.70 and not np.isnan(q.loc[D, "AUC"])
    F = dict(F1=q.loc[1, "false_alarms"] >= 3, F2=q.loc[14, "reliable"] < 90, F3=all(auc_bad(D) and q.loc[D, "rel_if_passed"] < 80 for D in (14, 28)), F4a=q.loc[365, "reliable"] >= q.loc[56, "reliable"] + 10, F4b=q.loc[365, "reliable"] < 90); v = lambda c, y, n: "INCOMPLETE" if used < 16 else y if c else n
    txt = "\n".join([f"used {used} turbines", "", T[["false_alarms", "median_fa", "reliable", "rel_ci", "rel_K", "rel_P"]].round(1).to_string(), "", "HOLD-OUT CHECK (first half sets, second half tests)", T[["passed", "rel_if_passed", "pass_ci", "rel_if_failed", "AUC", "AUC_ci"]].round(2).to_string(), "", "  ".join(f"{k} {'yes' if x else 'NO'}" for k, x in F.items()), "",
        "MAIN RESULTS: " + v(F["F1"] and F["F2"], "REPLICATED", "NOT REPLICATED"), "HOLD-OUT CHECK: " + v(F["F3"], "UNRELIABLE", "NOT SHOWN TO BE UNRELIABLE"), f"total time {(time.time()-t0)/60:.1f} min"]); open(a.out + "/summary.txt", "w").write(txt); print("\n" + txt)


if __name__ == "__main__":
    main()
