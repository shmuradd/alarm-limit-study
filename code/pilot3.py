#!/usr/bin/env python3
"""PILOT 3: why are alarm thresholds unreliable after a mode change, and can the waiting time be shortened?
Uses the detectors trained in pilot 2 (mode 1 only). Nothing is trained here.

PART A, the reason. A 99% threshold is set from 417 scores in four ways, with the channel means of the new mode known exactly:
  first    one run, its first 24 h          last     one run, its last 24 h (after any start-up effect)
  pieces   24 runs, 17 consecutive scores   singles  417 scores picked one by one from random runs and times
PART B, the remedy. The detector gets H hours of normal data (6, 12, 24 h from one run; 48 h and more from several 24 h runs), updates the
  channel means and sets its threshold by one of these methods:
  own      99% quantile of the new scores (pilot 2)
  shape    mean and spread of the new scores, tail shape borrowed from mode 1
  safe     shape + a 90% safety margin based on the number of INDEPENDENT scores (autocorrelation, at least as strong as in mode 1)
  crossfit safe, but every score uses channel means estimated from OTHER data (other half of the run, or other runs)

RULE, FIXED BEFORE ANY RESULT (READY is unchanged from pilot 2: false alarms <= 2% in at least 90% of draws, and detection >= 90% of the
raw detector with full knowledge; it must stay ready for every longer H)
  METHOD FOUND            some setup is ready within 24 h in both modes  -> confirm on modes 4, 5, 6
  NO METHOD WITHIN 24 H   otherwise -> stop looking for a method on this question
"""
import argparse, glob, os, re, time
import numpy as np, pandas as pd, torch
from scipy.stats import chi2
import pilot as p1, pilot2 as p2
from pilot import L, ONSET, FIRST, ROOT, higher_quantile

KINDS = ["raw", "detrended", "both", "instance"]; HOURS = {6: (1, 120), 12: (1, 240), 24: (1, 480), 48: (2, 480), 96: (4, 480), 168: (7, 480), 336: (14, 480)}
METHODS = ["own", "shape", "safe", "crossfit"]


def corr_time(S):                        # S (runs, time): 1 + 2 * sum of autocorrelations up to the first non-positive one
    D = S - S.mean(); v = (D * D).mean(); t = 1.0
    if v <= 0: return 1.0
    for k in range(1, S.shape[1] // 2):
        c = (D[:, k:] * D[:, :-k]).mean() / v
        if c <= 0: break
        t += 2 * c
    return t


def threshold(method, S, src):           # S (runs, time) new scores; src = mode 1 facts: threshold t, mean m, spread s, correlation time tau
    if method == "own": return higher_quantile(S.ravel(), 0.99)
    z = (src["t"] - src["m"]) / src["s"]; m, s = S.mean(), S.std()
    if method == "shape": return m + z * s
    ne = max(3.0, S.size / max(corr_time(S), src["tau"]))
    return m + 1.2816 * s / np.sqrt(ne) + z * s * np.sqrt((ne - 1) / chi2.ppf(0.10, ne - 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=f"{ROOT}/data/raw/reinartz"); ap.add_argument("--models", default=f"{ROOT}/runs/pilot2"); ap.add_argument("--out", default=f"{ROOT}/runs/pilot3")
    ap.add_argument("--targets", type=int, nargs="+", default=[2, 3]); ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    ap.add_argument("--hidden", type=int, default=128); ap.add_argument("--draws", type=int, default=40); ap.add_argument("--test_runs", type=int, default=8)
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; bs = 32768 if dev == "cuda" else 4096; os.makedirs(a.out, exist_ok=True)
    miss = [f"{k}_seed{s}.pt" for k in KINDS for s in a.seeds if not os.path.exists(f"{a.models}/{k}_seed{s}.pt")]
    if miss: raise SystemExit(f"STOP: models of pilot 2 not found in {a.models}: {miss[:3]}")
    have = {}
    for p in glob.glob(f"{a.data}/mode*_idv*.npz"):
        z = re.search(r"mode(\d)_idv(\d+)\.npz$", p)
        if z: have.setdefault(int(z[1]), {})[int(z[2])] = p
    faults = sorted(set.intersection(*[set(have.get(m, {})) for m in [1, 2, 3]])); D = {}     # the same faults as pilots 1 and 2
    for m in [1] + a.targets:
        X, f, r = [], [], []
        for k in faults: z = np.load(have[m][k]); X.append(z["X"][:, :, 1:].astype(np.float32)); r.append(z["runs"]); f.append(np.full(len(z["runs"]), k))
        D[m] = [np.concatenate(v) for v in (X, f, r)]
    X, f, r = D[1]; ids = np.unique(r); n = len(ids); N = X[np.isin(r, ids[:n // 2])][:, :ONSET].astype(np.float64)
    mu, sd = N.mean((0, 1)), N.std((0, 1)); keep = sd > 1e-6 * np.maximum(1, np.abs(mu)); mu, sd = mu[keep], sd[keep]; del N
    T = lambda v: torch.as_tensor(np.asarray(v, np.float64), device=dev); mu0, sd0 = T(mu), T(sd); Xcal = T(X[np.isin(r, ids[n * 6 // 10:n * 8 // 10])][:, :ONSET][:, :, keep]); G = {}
    for m in a.targets:
        X, f, r = D[m]; ids = np.unique(r); com = np.isin(r, ids[:len(ids) // 2]); te = np.zeros(len(r), bool)
        for k in faults: te[np.where((f == k) & ~com)[0][:a.test_runs]] = True
        C = T(X[com][:, :ONSET][:, :, keep]); G[m] = dict(test=T(X[te][:, :, keep]), f=f[te], C=C, mu=C.mean((0, 1)))
    del D
    ends = torch.arange(FIRST, 1200, 4, device=dev); nn_ = int((ends < ONSET).sum()); post = (ends > ONSET).cpu().numpy(); all_e = torch.arange(L - 1, ONSET, device=dev)
    print(f"{len(faults)} faults | {int(keep.sum())} channels | {a.draws} draws | {len(G[a.targets[0]]['C'])} normal runs to draw from per mode | device {dev}", flush=True)
    RA, RB, RF, t0 = [], [], [], time.time()
    for kind in KINDS:
        p1.windows = p2.instance_windows if kind == "instance" else p2.plain_windows; moves = kind in ("raw", "both")      # the other two ignore the mean
        for seed in a.seeds:
            t = time.time(); net = p1.Net(int(keep.sum()) * (2 if kind == "both" else 1), a.hidden).to(dev); net.load_state_dict(torch.load(f"{a.models}/{kind}_seed{seed}.pt", map_location=dev)); net.eval()
            sc = lambda X, mean, e: p2.score(net, p2.make(kind, X, mean, sd0), e, bs)
            S1 = sc(Xcal, mu0, torch.arange(FIRST, ONSET, device=dev)); src = dict(t=higher_quantile(S1.ravel(), 0.99), m=S1.mean(), s=S1.std(), tau=corr_time(S1))
            for m in a.targets:
                g = G[m]; C = g["C"]; rng = np.random.default_rng(20261225 + m); SC = sc(C, g["mu"], all_e); full = sc(g["test"], g["mu"], ends); w = SC.shape[1]; tag = dict(input=kind, seed=seed, mode=m)
                det = lambda S, th: float(np.mean([(S[g["f"] == k][:, post] > th).mean() for k in faults])); far = lambda S, th: float((S[:, :nn_] > th).mean())
                tf = higher_quantile(SC[:, FIRST - L + 1:].ravel(), 0.99); RF.append(dict(**tag, detection=det(full, tf), false_alarm=far(full, tf), hours_between_independent_scores=corr_time(SC) / 20))
                for d in range(a.draws):
                    o = rng.permutation(len(C)); st = rng.integers(0, w - 17, 24); q = 417
                    ways = dict(first=SC[o[0], :q], last=SC[o[0], w - q:], pieces=np.concatenate([SC[i, s:s + 17] for i, s in zip(np.resize(o, 24), st)]), singles=SC[rng.integers(0, len(C), q), rng.integers(0, w, q)])
                    RA += [dict(**tag, draw=d, way=k, false_alarm=far(full, higher_quantile(v, 0.99))) for k, v in ways.items()]
                    for H, (nr, h) in HOURS.items():
                        c = C[torch.as_tensor(np.resize(o, nr) if nr > len(o) else o[:nr], device=dev)][:, :h]; mean = c.mean((0, 1)); e = torch.arange(L - 1, h, device=dev); S = sc(c, mean, e)
                        Ste = sc(g["test"], mean, ends) if moves else full
                        if not moves: X2 = S
                        elif nr > 1: X2 = np.concatenate([sc(c[i:i + 1], (c.sum((0, 1)) - c[i].sum(0)) / ((nr - 1) * h), e) for i in range(nr)])
                        else: X2 = sc(c, c[:, :h // 2].mean((0, 1)), torch.arange(max(L - 1, h // 2), h, device=dev))
                        fair = higher_quantile(Ste[:, :nn_].ravel(), 0.99)                            # what the updated detector could do with a perfect 1% threshold
                        for M in METHODS:
                            th = threshold(M, X2 if M == "crossfit" else S, src); RB.append(dict(**tag, draw=d, hours=H, method=M, false_alarm=far(Ste, th), detection=det(Ste, th), perfect=det(Ste, fair) if M == "own" else np.nan))
            print(f"done {kind:9s} seed {seed}  {time.time()-t:.0f} s", flush=True)
    A, B, R = pd.DataFrame(RA), pd.DataFrame(RB), pd.DataFrame(RF)
    for n_, d_ in (("partA", A), ("partB", B), ("reference", R)): d_.to_csv(f"{a.out}/{n_}.csv", index=False)
    bar = R[R["input"] == "raw"].groupby("mode")["detection"].mean()
    g = B.assign(ok=B["false_alarm"] <= 0.02).groupby(["mode", "input", "method", "hours"]).agg(detection=("detection", "mean"), false_alarm=("false_alarm", "mean"), share_ok=("ok", "mean")).reset_index()
    g["ready"] = (g["share_ok"] >= 0.9) & (g["detection"] >= 0.9 * g["mode"].map(bar)); g.to_csv(a.out + "/readiness.csv", index=False); first = {}
    for key, q in g.groupby(["mode", "input", "method"]):
        q = q.sort_values("hours"); h = np.inf
        for ok, H in zip(q["ready"][::-1], q["hours"][::-1]):
            if not ok: break
            h = float(H)
        first[key] = h
    F = pd.Series(first).unstack(0); F.index.names = ["input", "method"]; F.columns = [f"mode {m}" for m in F.columns]; win = [i for i in F.index if (F.loc[i] <= 24).all()]
    show = lambda c: g.pivot_table(index=["mode", "input", "method"], columns="hours", values=c).round(3).to_string(); PA = A.groupby(["mode", "input", "way"])["false_alarm"].mean().unstack()[["first", "last", "pieces", "singles"]]
    txt = ["REFERENCE (means and 1% threshold from all normal runs)", R.groupby(["mode", "input"])[["detection", "false_alarm", "hours_between_independent_scores"]].mean().round(3).to_string(), "",
           "PART A: MEAN FALSE ALARMS, 417 scores each (target 0.01)", PA.round(3).to_string(), "", "PART B: DETECTION WITH A PERFECT 1% THRESHOLD, by hours used for the means",
           B[B["method"] == "own"].pivot_table(index=["mode", "input"], columns="hours", values="perfect").round(3).to_string(), "", "PART B: DETECTION", show("detection"), "", "PART B: MEAN FALSE ALARMS", show("false_alarm"), "",
           "PART B: SHARE OF DRAWS WITH FALSE ALARMS <= 2%", show("share_ok"), "", f"needed detection: " + ", ".join(f"mode {m} {0.9*v:.3f}" for m, v in bar.items()), "HOURS UNTIL READY (inf = not within 336 h)", F.to_string(), "",
           "DECISION BY THE RULE: " + ("METHOD FOUND " + str(win) if win else "NO METHOD WITHIN 24 H"), f"total time {(time.time()-t0)/60:.1f} min"]
    txt = "\n".join(txt); open(a.out + "/summary.txt", "w").write(txt); print("\n" + txt)


if __name__ == "__main__":
    main()
