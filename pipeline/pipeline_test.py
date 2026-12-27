#!/usr/bin/env python3
"""GAS PIPELINE TEST. Written 25 December 2026, before any detector was run on the real demand data.

Plant: Murad's 50 km pipeline (pipeline.py) driven by the measured hourly gas demand of Great Britain's local networks (Wilson 2019), scaled to
the pipeline and interpolated. One value every 5 minutes: inlet pressure, outlet flow, three line pressures. Noise: 0.05 bar (the value in Murad's
own simulator), flow 0.5% of reading.
Operating modes (inlet bar, mean flow kg/s): training 50/0.40; new 1: 55/0.40, 2: 46/0.40, 3: 50/0.48, 4: 50/0.32, 5: 55/0.48.
Detectors, trained in the training mode; channel means updated from H hours of normal data in the new mode:
  sigma  digital twin (steady Weymouth equation, fitted per sensor): largest standardised pressure residual
  ewma   the same residuals, EWMA with weight 0.1        cusum  the same residuals, two-sided CUSUM with k = 0.5
  pca    PCA (T2 + SPE) of the five signals              ae     autoencoder on 64-sample windows of the five signals (3 seeds)
Limit: 99% quantile of the scores in the H hours. Test: the NEXT 28 days. 40 random starting dates. All periods are contiguous.
Leak: 1e-5 m2 (one of Murad's sizes) at each of the three leak points, present during the whole test period.
PREDICTIONS, each needed in at least 4 of the 5 new modes
  P1  detection with a perfect 1% limit after 6 h is at least 95% of that after 336 h
  P2  with 24 h of data, mean false alarms are at least 3% (target 1%)
  P3  with 7 days, fewer than 90% of the draws have false alarms of 2% or less
  P4  288 scores from one day give at least 3% false alarms, 288 scores from random times of the same six weeks at most 1.5% (means known)
VERDICT  SAME PATTERN if P2, P3 and P4 hold for at least 4 of 5 detectors | PARTLY for 2 or 3 | DIFFERENT for 0 or 1. P1 is reported separately.
"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.signal import lfilter
import pipeline as P

HERE = os.path.dirname(os.path.abspath(__file__)); PER_H, L = 12, 64; HOURS = [6, 24, 96, 168, 336]; TEST = 28 * 24 * PER_H; LEAK = 1e-5
MODES = {0: (50, 0.40), 1: (55, 0.40), 2: (46, 0.40), 3: (50, 0.48), 4: (50, 0.32), 5: (55, 0.48)}; DET = ["sigma", "ewma", "cusum", "pca", "ae"]


def measure(demand_h, mode, leak, rng):
    pin, mean = MODES[mode]; m = demand_h / demand_h.mean() * mean; t = np.arange((len(m) - 1) * 60) / 60.0; d = np.interp(t, np.arange(len(m)), m)
    p, _, _ = P.simulate(d, pin=pin * 1e5, leak=leak, leak_area=np.full(len(d), LEAK) if leak else None); s = slice(4, None, 5); n = len(d[s])
    return np.column_stack([pin + rng.normal(0, 0.05, n), d[s] * (1 + rng.normal(0, 0.005, n)), p[s] / 1e5 + rng.normal(0, 0.05, (n, 3))])


class Twin:
    def __init__(s, M, kind): y = M[:, :1] ** 2 - M[:, 2:] ** 2; q = M[:, 1:2] ** 2; s.K = (y * q).sum(0) / (q * q).sum(); s.kind = kind; s.sd = s.feat(M).std(0); s.m0 = s.feat(M).mean(0)
    def feat(s, M): return M[:, 2:] - np.sqrt(np.maximum(M[:, :1] ** 2 - s.K * M[:, 1:2] ** 2, 1.0))
    def score(s, F, mean, st=1):
        z = (F - mean) / s.sd
        if s.kind == "ewma": z = lfilter([0.1], [1, -0.9], z, axis=0) / np.sqrt(0.1 / 1.9)
        if s.kind == "cusum":
            o = []
            for sg in (1, -1): c = np.cumsum(sg * z - 0.5, 0); o.append(c - np.minimum(np.minimum.accumulate(c, 0), 0))
            return np.maximum(*o).max(1)[::st]
        return np.abs(z).max(1)[::st]


class PCA:
    def __init__(s, M):
        s.m0, s.sd = M.mean(0), M.std(0) + 1e-9; Z = (M - s.m0) / s.sd; w, V = np.linalg.eigh(Z.T @ Z / len(Z)); w, V = w[::-1], V[:, ::-1]; k = int((np.cumsum(w) / w.sum() < 0.9).sum()) + 1
        s.w, s.V = w[:k], V[:, :k]; T, Q = s.parts(Z); s.lt, s.lq = np.quantile(T, 0.99), np.quantile(Q, 0.99); s.k = k
    def feat(s, M): return M
    def parts(s, Z): t = Z @ s.V; return (t * t / s.w).sum(1), ((Z - t @ s.V.T) ** 2).sum(1)
    def score(s, F, mean, st=1): T, Q = s.parts((F[::st] - mean) / s.sd); return T / s.lt + Q / s.lq


class AE:
    def __init__(s, M, seed, epochs):
        s.m0, s.sd = M.mean(0), M.std(0) + 1e-9; torch.manual_seed(seed); c = M.shape[1]; s.net = nn.Sequential(nn.Linear(L * c, 128), nn.ReLU(), nn.Linear(128, 16), nn.ReLU(), nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, L * c))
        opt = torch.optim.Adam(s.net.parameters(), 1e-3); W = s.win((M - s.m0) / s.sd, 2); n = len(W); week = np.arange(n) * 2 // (7 * 24 * PER_H); va = week % 5 == 4; g = np.random.default_rng(seed); tr = np.where(~va)[0]; best, state, wait = 9e9, None, 0
        for _ in range(epochs):
            p = g.permutation(tr)
            for i in range(0, len(p), 512): x = W[p[i:i + 512]].reshape(-1, L * c); opt.zero_grad(); ((s.net(x) - x) ** 2).mean().backward(); opt.step()
            with torch.no_grad(): x = W[np.where(va)[0]].reshape(-1, L * c); v = float(((s.net(x) - x) ** 2).mean())
            if v < best - 1e-5: best, state, wait = v, {k: t.clone() for k, t in s.net.state_dict().items()}, 0
            else: wait += 1
            if wait >= 3: break
        s.net.load_state_dict(state); s.val = best
    def win(s, Z, st): return torch.from_numpy(np.ascontiguousarray(Z, np.float32)).unfold(0, L, 1)[::st].transpose(1, 2)
    def feat(s, M): return M
    @torch.no_grad()
    def score(s, F, mean, st=1): W = s.win((F - mean) / s.sd, st); x = W.reshape(len(W), -1); return ((s.net(x) - x) ** 2).mean(1).numpy()


def limit(x): x = np.sort(x); return x[min(len(x), int(np.ceil((len(x) + 1) * 0.99))) - 1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--demand", default=f"{HERE}/gb_demand_2017_2018.csv"); ap.add_argument("--out", default=f"{HERE}/results"); ap.add_argument("--draws", type=int, default=40); ap.add_argument("--epochs", type=int, default=20); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); torch.set_num_threads(2); dem = pd.read_csv(a.demand)["gb_demand_kWh_cleaned"].to_numpy(float); rng = np.random.default_rng(20261227)
    D = {m: {k: measure(dem, m, k, rng) for k in ([None] if m == 0 else [None, "34", "56", "78"])} for m in MODES}; M0 = D[0][None]
    print(f"{len(dem)} hours, {len(M0)} samples per mode; lowest line pressure {min(D[m][k][:, 4].min() for m in D for k in D[m]):.1f} bar", flush=True)
    dets = [("sigma", 0, Twin(M0, "sigma")), ("ewma", 0, Twin(M0, "ewma")), ("cusum", 0, Twin(M0, "cusum")), ("pca", 0, PCA(M0))] + [("ae", s, AE(M0, s, a.epochs)) for s in (11, 22, 33)]
    print(f"detectors ready, {time.time()-t0:.0f} s", flush=True); H0 = HOURS[-1] * PER_H; starts = np.sort(np.random.default_rng(20261228).integers(0, len(M0) - H0 - TEST - L, a.draws)); A, B = [], []
    for name, seed, det in dets:
        st, pad = (3, L - 1) if name == "ae" else (1, 0)            # the autoencoder needs 63 earlier samples and is tested every 15 minutes
        for m in range(1, 6):
            F = {k: det.feat(v) for k, v in D[m].items()}; N = F[None]; tag = dict(detector=name, seed=seed, mode=m)
            for d, s in enumerate(starts):
                s = s + L; al = slice(s - pad, s + H0 + TEST); mean = N[s:s + H0 + TEST].mean(0); S = det.score(N[al], mean); te = S[H0:]; r = np.random.default_rng(d)
                A += [dict(**tag, draw=d, way=w, false_alarm=float((te > limit(v)).mean())) for w, v in dict(one_day=S[:288], random=S[r.integers(0, len(S), 288)]).items()]
                for H in HOURS:
                    h = H * PER_H; mean = N[s:s + h].mean(0)
                    if name in ("ewma", "cusum"): S = det.score(N[s:s + h + TEST], mean); C, te = S[:h], S[h:]
                    else: C, te = det.score(N[s - pad:s + h], mean), det.score(N[s + h - pad:s + h + TEST], mean, st)
                    th, fair = limit(C), limit(te); lk = [det.score(F[k][s + h - pad:s + h + TEST], mean, st) for k in ("34", "56", "78")]
                    B.append(dict(**tag, draw=d, hours=H, false_alarm=float((te > th).mean()), detection=float(np.mean([(x > th).mean() for x in lk])), perfect=float(np.mean([(x > fair).mean() for x in lk]))))
        print(f"done {name} {seed}  {time.time()-t0:.0f} s", flush=True)
    A, B = pd.DataFrame(A), pd.DataFrame(B); B["ok"] = B["false_alarm"] <= 0.02; A.to_csv(a.out + "/partA.csv", index=False); B.to_csv(a.out + "/partB.csv", index=False)
    pv = lambda c: B.pivot_table(index=["detector", "mode"], columns="hours", values=c).reindex(DET, level=0); wa = A.pivot_table(index=["detector", "mode"], columns="way", values="false_alarm").reindex(DET, level=0); f, o, pf = pv("false_alarm"), pv("ok"), pv("perfect"); lines, good = [], 0
    for k in DET:
        c = [int(v) for v in ((pf.loc[k][6] >= 0.95 * pf.loc[k][336]).sum(), (f.loc[k][24] >= 0.03).sum(), (o.loc[k][168] < 0.9).sum(), ((wa.loc[k]["one_day"] >= 0.03) & (wa.loc[k]["random"] <= 0.015)).sum())]
        h = min(c[1:]) >= 4; good += h; lines.append(f"  {k:6s} P1 {c[0]}/5   P2 {c[1]}/5  P3 {c[2]}/5  P4 {c[3]}/5   {'same pattern' if h else 'NOT the same'}")
    s = lambda x: x.round(3).to_string()
    txt = "\n".join(["FALSE ALARMS in the next 28 days, by hours of normal data (target 0.01)", s(f), "", "SHARE OF DRAWS WITH FALSE ALARMS <= 2%", s(o), "", "LEAK DETECTION with the usual limit", s(pv("detection")), "", "LEAK DETECTION with a perfect 1% limit", s(pf), "", "FALSE ALARMS from 288 scores", s(wa), "",
                     "PREDICTIONS (needed: 4 of 5 modes)", *lines, "", "VERDICT: " + ("SAME PATTERN" if good >= 4 else "PARTLY" if good >= 2 else "DIFFERENT"), f"total time {(time.time()-t0)/60:.1f} min"])
    open(a.out + "/summary.txt", "w").write(txt); print("\n" + txt)


if __name__ == "__main__":
    main()
