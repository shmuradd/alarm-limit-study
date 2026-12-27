#!/usr/bin/env python3
"""CAN A RECORD TELL WHETHER IT IS LONG ENOUGH?  Replay rule, tested on the 36 wind turbines. Written 25 December 2026. Needs wind2.py beside it.
Replay: set the limit on the FIRST half of the record, apply it to the SECOND half. READY if at most 2% of those scores exceed it.
The limit in use always comes from the whole record of D days; it is reliable if at most 2% of the next 28 days exceed it.
The rule was developed on the simulated pipeline and on invented data only. Turbine false alarms were known, replay results were not.
Detectors: ridge60_max with means from the record (first study) and ridge180_top with means kept from the fit. D = 14, 28, 56 days. 10 starts per recording.
Rival: integral autocorrelation time of the scores in the record (a long memory time says: wait).
PREDICTIONS for D = 28 days, needed for BOTH detectors
  T1  the share of reliable limits is at least 20 points higher for READY than for NOT READY records
  T2  AUC of the replay value for telling reliable from unreliable limits at least 0.70, lower end of the 95% interval (over turbines) above 0.60
  T3  READY records of 28 days are reliable at least as often as all records of 56 days (knowing is worth more than doubling the wait)
  T4  the AUC is at least 0.05 higher than that of the rival          T5  AUC within farm C alone at least 0.65
RULE WORKS if T1 to T5 hold for both detectors, PARTLY if T1 and T2 hold for both, else NO.  INCOMPLETE under 90 recordings or 36 turbines.
"""
import argparse, os, re, sys, time, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wind2 as W
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
DAY, F60, F180 = W.DAY, W.F60, W.F180; DAYS = [14, 28, 56]; TEST = 28 * DAY; DET = ["ridge60_max, new means", "ridge180_top, kept means"]


def memory(S):
    x = np.argsort(np.argsort(S)) / len(S); x = x - x.mean(); n = len(x); f = np.fft.rfft(x, 2 * n); r = np.fft.irfft(f * f.conj())[:n] / (x @ x); c = np.where(r <= 0)[0]; return 1 + 2 * r[1:c[0] if len(c) else n].sum()


def one(path, name, skip, draws):
    farm, num = re.search(r"Wind Farm (\w)/datasets/(\d+)\.csv", name).groups(); z = zipfile.ZipFile(path); head = pd.read_csv(z.open(name), sep=";", nrows=0).columns
    cols = [c for c in head if c.endswith("_avg") and c[:-4] not in skip]; d = pd.read_csv(z.open(name), sep=";", usecols=["asset_id", "train_test", "status_type_id"] + cols, dtype={c: "float32" for c in cols}); info = dict(farm=farm, turbine=f"{farm}{d['asset_id'].iloc[0]}", recording=int(num))
    d = d[(d["status_type_id"] == 0) & (d["train_test"] == "train")][cols]; a = d.iloc[:F60]; keep = [c for c in cols if a[c].isna().mean() < 0.05 and a[c].nunique() >= 50 and a[c].std() > 1e-6]; X = d[keep].ffill().bfill().to_numpy(float)
    if len(X) - F180 < 84 * DAY + 100 or len(keep) < 5: return info, None
    n0 = F180 * 4 // 5; R0 = W.ridge(X[:F180], n0); sd = X[:n0].std(0) + 1e-9
    with np.errstate(all="ignore"): top = np.argsort((R0[n0:] ** 2).mean(0) / ((X[n0:F180] - X[:n0].mean(0)) / sd).var(0))[:20]
    Q = [((R - R[:n].mean(0)) / np.maximum(R[:n].std(0), 0.01))[F180:] for R, n in ((W.ridge(X, F60), F60), (W.ridge(X, F180), F180))]; out = []; r = np.random.default_rng([20270101, ord(farm), int(num)])
    for k, s in enumerate(r.integers(0, len(X) - F180 - 84 * DAY, draws)):
        for det, F, new in ((DET[0], Q[0], True), (DET[1], Q[1][:, top], False)):
            sc = lambda a, b, c, d: np.abs(F[s + c:s + d] - (F[s + a:s + b].mean(0) if new else 0)).max(1)         # means from a..b, scores of c..d
            for D in DAYS:
                n, h = D * DAY, D * DAY // 2; S = sc(0, n, 0, n + TEST); x = W.limit(S[:n]); replay = (sc(0, h, h, n) > W.limit(sc(0, h, 0, h))).mean(); out.append(dict(info, detector=det, draw=k, days=D, false_alarm=(S[n:] > x).mean(), replay=replay, memory=memory(S[:n])))
    return info, out


def auc(v, ok):
    a, b = np.asarray(v)[ok], np.asarray(v)[~ok]
    if min(len(a), len(b)) < 5: return np.nan
    r = pd.Series(np.r_[b, a]).rank().to_numpy(); return (r[:len(b)].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--zip", default=f"{W.ROOT}/data/raw/care/care.zip"); ap.add_argument("--out", default=f"{W.ROOT}/runs/ready"); ap.add_argument("--draws", type=int, default=10); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); z = zipfile.ZipFile(a.zip); names = sorted(n for n in z.namelist() if "/datasets/" in n and n.endswith(".csv")); skip, rows, used = {}, [], 0
    for f in "ABC": d = W.table(z, f, "feature_description.csv", {"sensor_name", "is_angle", "is_counter"}); yes = lambda c: d[c].astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"]); skip[f] = set(d["sensor_name"][yes("is_angle") | yes("is_counter")])
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = {ex.submit(one, a.zip, n, skip[n.split("Wind Farm ")[1][0]], a.draws): n for n in names}
        for i, j in enumerate(as_completed(jobs), 1):
            try: info, out = j.result()
            except Exception as e: print(f"PROBLEM {jobs[j][-22:]}: {type(e).__name__} {e}", flush=True); continue
            if out: rows += out; used += 1
            else: print(f"NOT USED {info}", flush=True)
            if i % 10 == 0: print(f"{i}/{len(names)}  {time.time()-t0:.0f} s", flush=True)
    A = pd.DataFrame(rows).sort_values(["farm", "recording", "draw"], kind="stable"); A["ok"] = A["false_alarm"] <= 0.02; A["ready"] = A["replay"] <= 0.02; A.to_csv(a.out + "/ready.csv", index=False); nt = A["turbine"].nunique(); g = np.random.default_rng(3); tab, chk = [], {}
    for det in DET:
        for D in DAYS:
            d = A[(A["detector"] == det) & (A["days"] == D)]; G = [x for _, x in d.groupby("turbine")]; b = [auc(x["replay"], x["ok"].to_numpy()) for x in (pd.concat([G[i] for i in g.integers(0, len(G), len(G))]) for _ in range(500))]
            u = lambda q: auc(q["replay"], q["ok"].to_numpy()); m = lambda q: 100 * q["ok"].mean() if len(q) else np.nan
            tab.append(dict(detector=det, days=D, reliable=m(d), ready_share=100 * d["ready"].mean(), reliable_if_ready=m(d[d["ready"]]), reliable_if_not=m(d[~d["ready"]]), fa_if_ready=100 * d["false_alarm"][d["ready"]].mean(), fa_if_not=100 * d["false_alarm"][~d["ready"]].mean(), AUC=u(d), low=np.nanquantile(b, .025), high=np.nanquantile(b, .975), AUC_rival=auc(d["memory"], d["ok"].to_numpy()), AUC_A=u(d[d["farm"] == "A"]), AUC_B=u(d[d["farm"] == "B"]), AUC_C=u(d[d["farm"] == "C"])))
    T = pd.DataFrame(tab).set_index(["detector", "days"])
    for det in DET: q, q56 = T.loc[(det, 28)], T.loc[(det, 56)]; chk[det] = dict(T1=q["reliable_if_ready"] - q["reliable_if_not"] >= 20, T2=q["AUC"] >= .7 and q["low"] > .6, T3=q["reliable_if_ready"] >= q56["reliable"], T4=q["AUC"] >= q["AUC_rival"] + .05, T5=q["AUC_C"] >= .65)
    K = pd.DataFrame(chk).T; al = K.all(); v = "INCOMPLETE" if used < 90 or nt < 36 else "RULE WORKS" if al.all() else "PARTLY" if al["T1"] and al["T2"] else "NO"
    txt = "\n".join([f"used {used} recordings, {nt} turbines", "", T.iloc[:, :6].round(1).to_string(), "", T.iloc[:, 6:].round(2).to_string(), "", K.to_string(), "", "REPLAY RULE: " + v, f"total time {(time.time()-t0)/60:.1f} min"]); open(a.out + "/summary.txt", "w").write(txt); print("\n" + txt)


if __name__ == "__main__":
    main()
