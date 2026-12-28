#!/usr/bin/env python3
"""DOES A LIMIT THAT PASSED THE HOLD-OUT CHECK STAY RELIABLE?  Written 27 December 2026, before the data were downloaded again for this test.
WHY: in ready.py and fresh.py the check tested a limit from the FIRST HALF of the record, but the limit then judged was set again from the WHOLE record.
Here the limit that is judged is the very limit that was checked. Added after an outside review of the draft. The data are NOT fresh: all other results
on these 56 turbines are known, and so are simulated examples in which the checked limit gained much from passing. What was never computed on the turbines
is the later false alarm rate of the first-half limit.
Everything else is unchanged: same data, detectors, random moments (seeds), limit rule and 28-day test period right after the record.
  checked limit: means and 99% limit from the first half;  passed: at most 2% of the second half exceeds it;  reliable: at most 2% of the next 28 days.
MAIN CASES: detector of the first study, records of 14 and 28 days, 36 CARE turbines and 20 fresh turbines (four cases).
PREDICTIONS
  C1  in all four cases limits that passed are reliable at least 10 points more often than limits that failed
  C2  in all four cases fewer than 80% of the limits that passed are reliable
  C3  in all four cases a limit that passed is reliable at most 5 points more often than whole-record limits taken without any check
VERDICT (difference = reliable if passed minus reliable if failed; 95% interval from 2000 bootstrap samples of turbines)
  SUFFICIENT                     if at least 90% of the passed limits are reliable in all four cases
  INFORMATIVE BUT NOT SUFFICIENT if not SUFFICIENT and the interval of the difference lies above 0 in at least three of the four cases
  NOT SHOWN TO BE INFORMATIVE    otherwise
VALID only if the whole-record false alarms and check values equal the stored ones of ready.csv and draws.csv.  All other rows are for information.
"""
import argparse, glob, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zipfile
import wind2 as W, ready as Y, fresh as Z
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
DAY, TEST = W.DAY, W.TEST; DET = ["first study", "20 best, kept means"]


def row(sc, s, D):
    """sc(a, b, c, d): scores of rows c..d with means from rows a..b. The record is s..s+D days, the test the 28 days after it."""
    e, h = s + D * DAY, s + D * DAY // 2; x, y = W.limit(sc(s, e, s, e)), W.limit(sc(s, h, s, h))
    return dict(whole=(sc(s, e, e, e + TEST) > x).mean(), check=(sc(s, h, h, e) > y).mean(), checked=(sc(s, h, e, e + TEST) > y).mean())


def care(path, name, skip, draws=10):
    farm, num = re.search(r"Wind Farm (\w)/datasets/(\d+)\.csv", name).groups(); z = zipfile.ZipFile(path); head = pd.read_csv(z.open(name), sep=";", nrows=0).columns; F60, F180 = W.F60, W.F180
    cols = [c for c in head if c.endswith("_avg") and c[:-4] not in skip]; d = pd.read_csv(z.open(name), sep=";", usecols=["asset_id", "train_test", "status_type_id"] + cols, dtype={c: "float32" for c in cols}); info = dict(data="CARE", farm=farm, turbine=f"{farm}{d['asset_id'].iloc[0]}", recording=int(num))
    d = d[(d["status_type_id"] == 0) & (d["train_test"] == "train")][cols]; a = d.iloc[:F60]; keep = [c for c in cols if a[c].isna().mean() < 0.05 and a[c].nunique() >= 50 and a[c].std() > 1e-6]; X = d[keep].ffill().bfill().to_numpy(float); del d
    if len(X) - F180 < 84 * DAY + 100 or len(keep) < 5: return []
    n0 = F180 * 4 // 5; R0 = W.ridge(X[:F180], n0); sd = X[:n0].std(0) + 1e-9
    with np.errstate(all="ignore"): top = np.argsort((R0[n0:] ** 2).mean(0) / ((X[n0:F180] - X[:n0].mean(0)) / sd).var(0))[:20]
    Q = [((R - R[:n].mean(0)) / np.maximum(R[:n].std(0), 0.01))[F180:] for R, n in ((W.ridge(X, F60), F60), (W.ridge(X, F180), F180))]; out = []; r = np.random.default_rng([20270101, ord(farm), int(num)])
    for k, s in enumerate(r.integers(0, len(X) - F180 - 84 * DAY, draws)):
        for det, F, new in ((DET[0], Q[0], True), (DET[1], Q[1][:, top], False)):
            sc = lambda a, b, c, q: np.abs(F[c:q] - (F[a:b].mean(0) if new else 0)).max(1)
            out += [dict(info, detector=det, draw=k, days=D, **row(sc, s, D)) for D in (14, 28, 56)]
    return out


def farms(tag, files, status, cache, draws=40):
    p = os.path.join(cache, tag + ".pkl")
    if os.path.exists(p): d, n, N = pd.read_pickle(p)
    else: d, n, N = Z.load(files, status); pd.to_pickle((d, n, N), p)
    F0, F1 = 60 * DAY, 180 * DAY; a = d.iloc[:F0]; cols = [c for c in d.columns if a[c].nunique() >= 50 and a[c].std() > 1e-6]; X = d[cols].to_numpy(float)
    def fit(k): m, s = X[:k].mean(0), X[:k].std(0) + 1e-9; V = (X - m) / s; P = np.linalg.inv(V[:k].T @ V[:k] / k + 1e-3 * np.eye(len(cols))); return V @ (P / np.diag(P)), V
    lo, hi = F1 + 365 * DAY, len(X) - TEST
    if hi - lo < 100 * DAY or len(cols) < 8: return []
    R, _ = fit(F0); A = (R - R[:F0].mean(0)) / np.maximum(R[:F0].std(0), 0.01); k = F1 * 4 // 5; R, V = fit(k); top = np.argsort((R[k:F1] ** 2).mean(0) / np.maximum(V[k:F1].var(0), 1e-12))[:20]; R, _ = fit(F1); B = ((R - R[:F1].mean(0)) / np.maximum(R[:F1].std(0), 0.01))[:, top]; out = []
    for w, e in enumerate(np.random.default_rng([20270102, ord(tag[0]), int(tag[1:])]).integers(lo, hi, draws)):
        for det, F, new in ((DET[0], A, True), (DET[1], B, False)):
            sc = lambda a, b, c, q: np.abs(F[c:q] - (F[a:b].mean(0) if new else 0)).max(1)
            out += [dict(data="fresh", farm=tag[0], turbine=tag, recording=0, detector=det, draw=w, days=D, **row(sc, e - D * DAY, D)) for D in Z.DAYS if D > 1]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--care"); ap.add_argument("--farms"); ap.add_argument("--cache"); ap.add_argument("--stored", help="folder with ready/ready.csv and fresh/draws.csv"); ap.add_argument("--out"); ap.add_argument("--workers", type=int, default=2); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    z = zipfile.ZipFile(a.care); skip, J, rows = {}, {}, []; yes = lambda x: x.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])
    for f in "ABC": d = W.table(z, f, "feature_description.csv", {"sensor_name", "is_angle", "is_counter"}); skip[f] = set(d["sensor_name"][yes(d["is_angle"]) | yes(d["is_counter"])])
    for p in sorted(glob.glob(a.farms + "/*_SCADA_*.zip")):
        for n in zipfile.ZipFile(p).namelist():
            m = re.search(r"(Turbine_Data|Status)_(Kelmarsh|Penmanshiel)_(\d+)_(\d{4})-", n)
            if m and n.endswith(".csv") and int(m[4]) in Z.YEARS: J.setdefault(f"{m[2][0]}{int(m[3]):02d}", ([], []))[m[1] == "Status"].append((p, n))
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = [ex.submit(care, a.care, n, skip[n.split("Wind Farm ")[1][0]]) for n in sorted(z.namelist()) if "/datasets/" in n and n.endswith(".csv")] + [ex.submit(farms, t, f, s, a.cache) for t, (f, s) in J.items()]
        for i, j in enumerate(as_completed(jobs), 1):
            rows += j.result()
            if i % 10 == 0: print(f"{i}/{len(jobs)}  {time.time()-t0:.0f} s", flush=True)
    A = pd.DataFrame(rows).sort_values(["data", "farm", "turbine", "recording", "draw"], kind="stable"); A.to_csv(a.out + "/checked.csv", index=False)
    r = pd.read_csv(a.stored + "/ready/ready.csv").rename(columns={"false_alarm": "w0", "replay": "c0"}); r["data"] = "CARE"; f = pd.read_csv(a.stored + "/fresh/draws.csv").drop(columns="days").rename(columns={"false_alarm": "w0", "check": "c0", "H": "days"}); f["data"], f["recording"] = "fresh", 0
    r["detector"] = r["detector"].map({Y.DET[0]: DET[0], Y.DET[1]: DET[1]}); key = ["data", "turbine", "recording", "detector", "draw", "days"]; S = pd.concat([r, f])[key + ["w0", "c0"]]; M = A.merge(S, on=key, how="left"); gap = max((M["whole"] - M["w0"]).abs().max(), (M["check"] - M["c0"]).abs().max()); miss = int(M["w0"].isna().sum()); nS = int((S["days"] > 1).sum()); valid = miss == 0 and gap < 1e-9 and len(A) == nS
    txt = [f"{A[A.data == 'CARE'].turbine.nunique()} CARE turbines, {A[A.data == 'fresh'].turbine.nunique()} fresh turbines, {len(A)} rows (stored {nS}), not matched {miss}, largest gap to stored values {gap:.2e}: {'VALID' if valid else 'NOT VALID'}"]
    A["pas"], A["ok"], A["okw"] = A["check"] <= .02, A["checked"] <= .02, A["whole"] <= .02; g = np.random.default_rng(5); T = []
    for (D_, det, D), d in A.groupby(["data", "detector", "days"]):
        G = [x[["pas", "ok", "okw"]].to_numpy(float) for _, x in d.groupby("turbine")]
        def stat(q): p = q[:, 0] == 1; P, F_ = (100 * q[p, 1].mean(), 100 * q[~p, 1].mean()) if p.any() and (~p).any() else (np.nan, np.nan); return P, F_, P - F_, P - 100 * q[:, 2].mean()
        b = np.array([stat(np.concatenate([G[i] for i in g.integers(0, len(G), len(G))])) for _ in range(2000)]); s = stat(np.concatenate(G)); ci = np.nanquantile(b, [.025, .975], axis=0)
        T.append(dict(data=D_, detector=det, days=D, passed=100 * d["pas"].mean(), whole_all=100 * d["okw"].mean(), checked_all=100 * d["ok"].mean(), if_passed=s[0], p_lo=ci[0, 0], p_hi=ci[1, 0], if_failed=s[1], diff=s[2], d_lo=ci[0, 2], d_hi=ci[1, 2], gain=s[3], g_lo=ci[0, 3], g_hi=ci[1, 3], fa_passed=100 * d["checked"][d["pas"]].mean(), fa_failed=100 * d["checked"][~d["pas"]].mean(), AUC=Z.auc(d["check"], d["ok"])))
    T = pd.DataFrame(T); T.to_csv(a.out + "/table.csv", index=False); q = T[(T.detector == DET[0]) & T.days.isin([14, 28])]; C = dict(C1=(q["diff"] >= 10).all(), C2=(q["if_passed"] < 80).all(), C3=(q["gain"] <= 5).all())
    v = "NOT VALID" if not valid else "SUFFICIENT" if (q["if_passed"] >= 90).all() else "INFORMATIVE BUT NOT SUFFICIENT" if (q["d_lo"] > 0).sum() >= 3 else "NOT SHOWN TO BE INFORMATIVE"
    txt += ["", T.round(2).to_string(), "", "  ".join(f"{k} {'yes' if x else 'NO'}" for k, x in C.items()), "HOLD-OUT CHECK OF THE CHECKED LIMIT: " + v, f"total time {(time.time()-t0)/60:.1f} min"]; open(a.out + "/summary.txt", "w").write("\n".join(txt)); print("\n".join(txt))


if __name__ == "__main__":
    main()
