#!/usr/bin/env python3
"""REAL MACHINE TEST: air compressor of a Porto metro train (MetroPT-3). Written 25 December 2026 after seeing only the file structure
(size, columns, gaps, rows per month), before any signal was looked at and before any detector was run.

Data: 10 s readings averaged over 5 minutes (at least 20 readings), only while the unit is recorded; time is counted in OPERATING hours.
Normal data: everything except each reported air leak, from 48 h before its start to 24 h after its end or repair.
Training: February 2020. Residuals: each of the 7 analogue signals predicted by ridge regression from the other 14 signals, divided by its February spread.
Evaluation: March to August. From 40 random starting points: channel means and the limit (99% quantile) are set from H hours, the test is the next 28 days
(672 operating hours) of normal data. This is what happens when a monitoring system is set up anew, for example after a repair.
Detectors: largest standardised residual after an EWMA with weight 1 (no memory), 0.5, 0.2, 0.1, 0.05, 0.02. For information only: cusum, pca, autoencoder.
PREDICTIONS (R1 to R4 were stored before the download)
  R1  weight 0.1, 24 h: mean false alarms at least 3% (target 1%)
  R2  weight 0.1, 7 days (168 h): fewer than 90% of draws have false alarms of 2% or less
  R3  with 24 h, false alarms rise with memory over the six weights: rank correlation at least 0.9
  R4  with 168 h, weight 0.02 has a lower share of reliable limits than weight 1
  R5  weight 1 (no memory), 24 h: mean false alarms at least 3%. Added 25 December after a trial on invented data, before any real signal was seen:
      R1 and R2 also held for pure random noise, so alone they say nothing about the machine. R5 does not hold for noise.
Main message CONFIRMED if R1, R2 and R5 hold. Memory idea CONFIRMED if R3 and R4 hold.
"""
import argparse, glob, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.signal import lfilter
from scipy.stats import spearmanr

ROOT = os.environ.get("KF_ROOT", "."); PER_H, L = 12, 64; HOURS = [6, 24, 96, 168, 336]; TEST = 672 * PER_H; WEIGHTS = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02]
ANALOG = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
LEAKS = [("2020-04-18 00:00", "2020-04-18 23:59", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00", "2020-05-30 12:00"), ("2020-06-05 10:00", "2020-06-07 14:30", "2020-06-08 16:00"), ("2020-07-15 14:30", "2020-07-15 19:00", "2020-07-16 00:00")]


def limit(x): x = np.sort(x); return x[min(len(x), int(np.ceil((len(x) + 1) * 0.99))) - 1]


class Residual:
    def __init__(s, X, cols):
        s.a = [cols.index(c) for c in ANALOG]; s.m, s.sd = X.mean(0), X.std(0) + 1e-6; Z = (X - s.m) / s.sd; n = Z.shape[1]; s.W = np.zeros((n, len(s.a)))
        for j, i in enumerate(s.a): o = [k for k in range(n) if k != i]; A = Z[:, o]; s.W[o, j] = np.linalg.solve(A.T @ A + 1e-3 * len(A) * np.eye(n - 1), A.T @ Z[:, i])
        s.r = 1.0; R = s.feat(X); s.r = R.std(0) + 1e-9
    def feat(s, X): Z = (X - s.m) / s.sd; return (Z[:, s.a] - Z @ s.W) / s.r


def ewma(F, mean, w): z = F - mean; return np.abs(z if w == 1 else lfilter([w], [1, w - 1], z, axis=0) / np.sqrt(w / (2 - w))).max(1)


def cusum(F, mean, _):
    o = []
    for g in (1, -1): c = np.cumsum(g * (F - mean) - 0.5, 0); o.append(c - np.minimum(np.minimum.accumulate(c, 0), 0))
    return np.maximum(*o).max(1)


class PCA:
    def __init__(s, X):
        s.sd = X.std(0) + 1e-6; Z = (X - X.mean(0)) / s.sd; w, V = np.linalg.eigh(Z.T @ Z / len(Z)); w, V = np.maximum(w[::-1], 1e-9), V[:, ::-1]; k = int((np.cumsum(w) / w.sum() < 0.9).sum()) + 1
        s.w, s.V = w[:k], V[:, :k]; T, Q = s.parts(Z); s.lt, s.lq = np.quantile(T, 0.99), np.quantile(Q, 0.99)
    def parts(s, Z): t = Z @ s.V; return (t * t / s.w).sum(1), ((Z - t @ s.V.T) ** 2).sum(1)
    def __call__(s, F, mean, _): T, Q = s.parts((F - mean) / s.sd); return T / s.lt + Q / s.lq


class AE:                                # the first 63 scores of a segment repeat the first full window
    def __init__(s, X, seed=11, epochs=30):
        s.sd = X.std(0) + 1e-6; c = X.shape[1]; torch.manual_seed(seed); s.net = nn.Sequential(nn.Linear(L * c, 128), nn.ReLU(), nn.Linear(128, 16), nn.ReLU(), nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, L * c))
        opt = torch.optim.Adam(s.net.parameters(), 1e-3); W = s.win((X - X.mean(0)) / s.sd); n = len(W) * 4 // 5; g = np.random.default_rng(seed); best, st, wait = 9e9, None, 0
        for _ in range(epochs):
            p = g.permutation(n)
            for i in range(0, n, 256): x = W[p[i:i + 256]].reshape(-1, L * c); opt.zero_grad(); ((s.net(x) - x) ** 2).mean().backward(); opt.step()
            with torch.no_grad(): x = W[n:].reshape(-1, L * c); v = float(((s.net(x) - x) ** 2).mean())
            if v < best - 1e-5: best, st, wait = v, {k: t.clone() for k, t in s.net.state_dict().items()}, 0
            else: wait += 1
            if wait >= 4: break
        s.net.load_state_dict(st)
    def win(s, Z): return torch.from_numpy(np.ascontiguousarray(np.clip(Z, -20, 20), np.float32)).unfold(0, L, 1).transpose(1, 2)
    @torch.no_grad()
    def __call__(s, F, mean, _): W = s.win((F - mean) / s.sd); x = W.reshape(len(W), -1); e = ((s.net(x) - x) ** 2).mean(1).numpy(); return np.r_[np.full(L - 1, e[0]), e]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", default=f"{ROOT}/data/raw/metropt/MetroPT3(AirCompressor).csv"); ap.add_argument("--out", default=f"{ROOT}/runs/metro"); ap.add_argument("--draws", type=int, default=40); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    d = pd.read_csv(a.csv, index_col=0, parse_dates=["timestamp"]).set_index("timestamp"); cols = list(d.columns); g = d.resample("5min"); M = g.mean()[g.size() >= 20].dropna(); T, X = M.index, M.to_numpy(float); bad = np.zeros(len(T), bool)
    for s, e, rep in LEAKS: bad |= (T >= pd.Timestamp(s) - pd.Timedelta("48h")) & (T <= pd.Timestamp(rep) + pd.Timedelta("24h"))
    tr = np.asarray(T < "2020-03-01") & ~bad; ev = np.asarray(T >= "2020-03-01") & ~bad; Xt, Xe, Te = X[tr], X[ev], T[ev]; res = Residual(Xt, cols)
    print(f"{len(X)} five-minute values | training {tr.sum()/PER_H:.0f} h | normal evaluation {ev.sum()/PER_H:.0f} h | excluded around leaks {bad.sum()/PER_H:.0f} h", flush=True)
    last = len(Xe) - HOURS[-1] * PER_H - TEST
    if last < 1000: raise SystemExit("STOP: not enough normal data. Send this to Claude.")
    starts = np.sort(np.random.default_rng(20261229).integers(0, last, a.draws)); torch.set_num_threads(4)
    dets = {f"ewma {w:g}": (res.feat, ewma, w) for w in WEIGHTS} | {"cusum": (res.feat, cusum, 0), "pca": (lambda x: x, PCA(Xt), 0), "autoencoder": (lambda x: x, AE(Xt), 0)}; A, B, C = [], [], []
    for name, (feat, score, w) in dets.items():
        F, Fall = feat(Xe), feat(X)
        for k, s in enumerate(starts):
            n0 = HOURS[-1] * PER_H; S = score(F[s:s + n0 + TEST], F[s:s + n0 + TEST].mean(0), w); r = np.random.default_rng(k)
            A += [dict(detector=name, draw=k, way=v, false_alarm=(S[n0:] > limit(x)).mean()) for v, x in dict(one_day=S[:288], random=S[r.integers(0, len(S), 288)]).items()]
            for H in HOURS: h = H * PER_H; S = score(F[s:s + h + TEST], F[s:s + h].mean(0), w); B.append(dict(detector=name, draw=k, hours=H, false_alarm=(S[h:] > limit(S[:h])).mean()))
        for q, (s, e, _) in enumerate(LEAKS):                       # information only: the last 168 normal hours before each leak set means and limit
            pre = np.where(~bad & np.asarray(T < s))[0][-168 * PER_H:]; lk = np.where(np.asarray((T >= s) & (T <= e)))[0]
            if len(lk): S = score(np.concatenate([Fall[pre], Fall[lk]]), Fall[pre].mean(0), w); C.append(dict(detector=name, leak=q + 1, share=(S[len(pre):] > limit(S[:len(pre)])).mean()))
        print(f"done {name}  {time.time()-t0:.0f} s", flush=True)
    A, B, C = map(pd.DataFrame, (A, B, C)); B["ok"] = B["false_alarm"] <= 0.02; order = list(dets); [v.to_csv(f"{a.out}/{k}.csv", index=False) for k, v in dict(partA=A, partB=B, leaks=C).items()]
    f, o = [B.pivot_table(index="detector", columns="hours", values=c).reindex(order) for c in ("false_alarm", "ok")]; m = [f"ewma {w:g}" for w in WEIGHTS]; rho = spearmanr(np.arange(6), f.loc[m, 24]).statistic
    R = [f.loc["ewma 0.1", 24] >= 0.03, o.loc["ewma 0.1", 168] < 0.9, rho >= 0.9, o.loc["ewma 0.02", 168] < o.loc["ewma 1", 168], f.loc["ewma 1", 24] >= 0.03]; y = ["NO", "yes"]; s = lambda x: x.round(3).to_string()
    txt = "\n".join(["FALSE ALARMS in the next 672 operating hours, by hours of normal data (target 0.01)", s(f), "", "SHARE OF DRAWS WITH FALSE ALARMS <= 2%", s(o), "", "FALSE ALARMS from 288 scores (means known)", s(A.pivot_table(index="detector", columns="way", values="false_alarm").reindex(order)), "",
        "INFORMATION ONLY: share of each reported air leak above the limit", s(C.pivot_table(index="detector", columns="leak", values="share").reindex(order)), "", f"R1 {y[int(R[0])]}   false alarms, weight 0.1, 24 h: {100*f.loc['ewma 0.1', 24]:.1f}%", f"R2 {y[int(R[1])]}   reliable limits, weight 0.1, 168 h: {100*o.loc['ewma 0.1', 168]:.0f}%",
        f"R3 {y[int(R[2])]}   rank correlation of memory and false alarms: {rho:.2f}", f"R4 {y[int(R[3])]}   reliable limits with 168 h: longest memory {100*o.loc['ewma 0.02', 168]:.0f}%, no memory {100*o.loc['ewma 1', 168]:.0f}%", f"R5 {y[int(R[4])]}   false alarms, no memory, 24 h: {100*f.loc['ewma 1', 24]:.1f}%", "",
        "MAIN MESSAGE: " + ("CONFIRMED" if R[0] and R[1] and R[4] else "NOT CONFIRMED"), "MEMORY IDEA: " + ("CONFIRMED" if R[2] and R[3] else "NOT CONFIRMED"), f"total time {(time.time()-t0)/60:.1f} min"])
    open(a.out + "/summary.txt", "w").write(txt); print("\n" + txt)


if __name__ == "__main__":
    main()
