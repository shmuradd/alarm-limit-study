#!/usr/bin/env python3
"""PILOT 2: after a plant moves to a new operating mode, how many hours of normal data does a fault detector need?

Detectors are trained on mode 1 only. In a new mode (2 or 3) they receive the first H hours of ONE fault-free run ("commissioning data")
and use it to update the inputs (channel means, or means and scales) and, if possible, the alarm threshold.
Repeated for several commissioning runs, because a plant gets only one and it may be an unlucky one.
Inputs:  raw | detrended (minus the mean of the previous 128 samples) | both (raw and detrended together) |
         instance (each window minus its own mean, divided by its own spread: close to published instance normalisation)
Thresholds:  mode1 (kept from mode 1) | own (99% quantile of the commissioning scores; mode1 is used while fewer than 40 scores exist)

RULE, FIXED BEFORE ANY RESULT
  READY at H hours: false alarms <= 2% for at least 90% of the commissioning runs (over seeds), AND mean detection >= 90% of the reference.
  Reference: raw detector whose mean and 1% threshold come from ALL commissioning runs of that mode. A setup must stay ready for every longer H.
  CONTINUE      raw is not ready within 3 h in either mode, and some level-removing input needs at most half of raw's hours in BOTH modes
  PROBLEM ONLY  raw is not ready within 3 h in either mode, but no input is that much faster
  TOO EASY      raw is ready within 3 h in at least one mode
Usage: python pilot2.py        (needs pilot.py in the same folder and the data of the first pilot)
"""
import argparse, glob, json, os, re, time
import numpy as np, pandas as pd, torch
import pilot as p1
from pilot import L, ONSET, FIRST, ROOT, higher_quantile

KINDS = ["raw", "detrended", "both", "instance"]; HOURS = [0, 1, 3, 6, 12, 24]; plain_windows = p1.windows


def instance_windows(F, run, end):
    w = plain_windows(F, run, end); return ((w - w.mean(1, keepdim=True)) / (w.std(1, keepdim=True) + 0.1)).clamp(-20, 20)


def detrend(Y, n=128):
    c = torch.cat([torch.zeros_like(Y[:, :1]), Y.cumsum(1)], 1); k = torch.arange(Y.shape[1], device=Y.device); lo = (k - n).clamp(min=0)
    m = (c[:, k] - c[:, lo]) / (k - lo).clamp(min=1)[None, :, None]; m[:, 0] = Y[:, 0]; return Y - m


def make(kind, X, mu, sd):               # X, mu, sd: float64 tensors on the device
    Y = (X - mu) / sd
    if kind == "instance": return Y.float()
    parts = ([Y] if kind != "detrended" else []) + ([detrend(Y)] if kind != "raw" else [])
    return torch.cat(parts, -1).clamp(-20, 20).float()


@torch.no_grad()
def score(net, Z, ends, bs):
    r = torch.arange(len(Z), device=Z.device).repeat_interleave(len(ends)); e = ends.repeat(len(Z))
    return torch.cat([net(p1.windows(Z, r[i:i + bs], e[i:i + bs])) for i in range(0, len(r), bs)]).view(len(Z), -1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=f"{ROOT}/data/raw/reinartz"); ap.add_argument("--out", default=f"{ROOT}/runs/pilot2")
    ap.add_argument("--targets", type=int, nargs="+", default=[2, 3]); ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--hidden", type=int, default=128); ap.add_argument("--draws", type=int, default=16); ap.add_argument("--test_runs", type=int, default=8)
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; bs = 32768 if dev == "cuda" else 4096; os.makedirs(a.out, exist_ok=True)
    have = {}
    for p in glob.glob(f"{a.data}/mode*_idv*.npz"):
        z = re.search(r"mode(\d)_idv(\d+)\.npz$", p)
        if z: have.setdefault(int(z[1]), {})[int(z[2])] = p
    modes = [1] + a.targets; faults = sorted(set.intersection(*[set(have.get(m, {})) for m in modes]))
    if not faults: raise SystemExit("STOP: data not found in " + a.data)
    D = {}
    for m in modes:
        X, f, r = [], [], []
        for k in faults: z = np.load(have[m][k]); X.append(z["X"][:, :, 1:].astype(np.float32)); r.append(z["runs"]); f.append(np.full(len(z["runs"]), k))
        D[m] = [np.concatenate(v) for v in (X, f, r)]
    # mode 1: the same split by run number as in pilot 1
    X, f, r = D[1]; ids = np.unique(r); n = len(ids); cut = dict(train=ids[:n // 2], val=ids[n // 2:n * 6 // 10], cal=ids[n * 6 // 10:n * 8 // 10])
    N = X[np.isin(r, cut["train"])][:, :ONSET].astype(np.float64); mu, sd = N.mean((0, 1)), N.std((0, 1)); keep = sd > 1e-6 * np.maximum(1, np.abs(mu)); mu, sd = mu[keep], sd[keep]; del N
    T = lambda v: torch.as_tensor(np.asarray(v, np.float64), device=dev); mu0, sd0 = T(mu), T(sd)
    S1 = {k: T(X[np.isin(r, c)][:, :, keep]) for k, c in cut.items()}
    G = {}
    for m in a.targets:                   # first half of the run numbers: commissioning; second half: test
        X, f, r = D[m]; ids = np.unique(r); com = np.isin(r, ids[:len(ids) // 2]); te = np.zeros(len(r), bool)
        for k in faults: te[np.where((f == k) & ~com)[0][:a.test_runs]] = True
        c = np.where(com)[0]; dr = c[np.random.default_rng(20261224 + m).permutation(len(c))[:a.draws]]
        full = X[com][:, :ONSET][:, :, keep].astype(np.float64)
        G[m] = dict(test=T(X[te][:, :, keep]), f=f[te], draws=T(X[dr][:, :ONSET][:, :, keep]), cal=T(X[com][::3][:, :ONSET][:, :, keep]), mu=T(full.mean((0, 1))), sd=T(full.std((0, 1)))); del full
    del D
    ends = torch.arange(FIRST, 1200, 4, device=dev); e_n = ends[ends < ONSET]; nn_ = len(e_n); post = (ends > ONSET).cpu().numpy()
    print(f"{len(faults)} faults | {int(keep.sum())} channels | {a.draws} commissioning runs per mode | {len(G[a.targets[0]]['f'])} test runs per mode | device {dev}", flush=True)
    rows, ref, t0 = [], [], time.time()

    def measure(S, thr, f, tag):
        P = S[:, post] > thr; rows.append(dict(**tag, false_alarm=(S[:, :nn_] > thr).mean(), detection=np.mean([P[f == k].mean() for k in faults])))

    for kind in KINDS:
        p1.windows = instance_windows if kind == "instance" else plain_windows
        Ftr, Fva, Zc = [make(kind, S1[k], mu0, sd0) for k in ("train", "val", "cal")]
        for seed in a.seeds:
            done = f"{a.out}/{kind}_seed{seed}.json"
            if os.path.exists(done): o = json.load(open(done)); rows += o["rows"]; ref += o["ref"]; continue
            t = time.time(); k0, r0 = len(rows), len(ref)
            net, vl, be = p1.train(Ftr, Fva, seed, a.epochs, a.hidden, dev); t1 = higher_quantile(score(net, Zc, e_n, bs).ravel(), 0.99)
            for m in a.targets:
                g = G[m]
                for upd in ("mean", "mean+scale"):
                    s = sd0 if upd == "mean" else torch.where(g["sd"] > 1e-3 * sd0, g["sd"], sd0)
                    thr = higher_quantile(score(net, make(kind, g["cal"], g["mu"], s), e_n, bs).ravel(), 0.99); S = score(net, make(kind, g["test"], g["mu"], s), ends, bs)
                    ref.append(dict(input=kind, seed=seed, mode=m, update=upd, detection=float(np.mean([(S[g["f"] == k][:, post] > thr).mean() for k in faults])), false_alarm=float((S[:, :nn_] > thr).mean())))
                S = score(net, make(kind, g["test"], mu0, sd0), ends, bs)
                for upd in ("mean", "mean+scale"):
                    for th in ("mode1", "own"): measure(S, t1, g["f"], dict(input=kind, seed=seed, mode=m, update=upd, threshold=th, hours=0, draw=0))
                for H in HOURS[1:]:
                    h = H * 20
                    for d in range(len(g["draws"])):
                        c = g["draws"][d:d + 1, :h]; mean = c.mean((0, 1)); var = c.var((0, 1), unbiased=False)
                        for upd in ("mean", "mean+scale"):
                            s = sd0 if upd == "mean" else ((h * var + 60 * sd0 ** 2) / (h + 60)).sqrt()      # short records lean on the mode 1 scale
                            if not (kind == "detrended" and upd == "mean" and (H, d) != (HOURS[1], 0)): S = score(net, make(kind, g["test"], mean, s), ends, bs)
                            if kind == "detrended" and upd == "mean": S = base = S if (H, d) == (HOURS[1], 0) else base   # detrending ignores the mean
                            tag = dict(input=kind, seed=seed, mode=m, update=upd, hours=H, draw=d); own = t1
                            if h - (L - 1) >= 40: own = higher_quantile(score(net, make(kind, c, mean, s), torch.arange(L - 1, h, device=dev), bs).ravel(), 0.99)
                            measure(S, t1, g["f"], dict(**tag, threshold="mode1")); measure(S, own, g["f"], dict(**tag, threshold="own"))
            torch.save(net.state_dict(), f"{a.out}/{kind}_seed{seed}.pt"); json.dump(dict(rows=rows[k0:], ref=ref[r0:]), open(done, "w"), default=float)
            print(f"done {kind:9s} seed {seed}  val loss {vl:.3f} (epoch {be})  {time.time()-t:.0f} s", flush=True)
    A, R = pd.DataFrame(rows), pd.DataFrame(ref); A.to_csv(a.out + "/all.csv", index=False); R.to_csv(a.out + "/reference.csv", index=False)
    bar = R[(R["input"] == "raw") & (R["update"] == "mean")].groupby("mode")["detection"].mean()
    g = A.assign(ok=A["false_alarm"] <= 0.02).groupby(["mode", "input", "update", "threshold", "hours"]).agg(detection=("detection", "mean"), false_alarm=("false_alarm", "mean"), share_ok=("ok", "mean")).reset_index()
    g["ready"] = (g["share_ok"] >= 0.9) & (g["detection"] >= 0.9 * g["mode"].map(bar)); g.to_csv(a.out + "/readiness.csv", index=False)
    first = {}
    for key, q in g.groupby(["mode", "input", "update", "threshold"]):
        q = q.sort_values("hours"); ok = q["ready"].to_numpy(); h = np.inf
        for i in range(len(ok) - 1, -1, -1):
            if not ok[i]: break
            h = q["hours"].iloc[i]
        first[key] = float(h)
    F = pd.Series(first).unstack(0); F.index.names = ["input", "update", "threshold"]; F.columns = [f"mode {m}" for m in F.columns]
    raw = F.loc["raw"].min(); fast = [i for i in F.index if i[0] != "raw" and all(np.isfinite(F.loc[i]) & (F.loc[i] <= raw.where(np.isfinite(raw), 48) / 2))]
    v = "TOO EASY" if (raw <= 3).any() else "CONTINUE" if fast else "PROBLEM ONLY"
    show = lambda c: g.pivot_table(index=["mode", "input", "update", "threshold"], columns="hours", values=c).round(3).to_string()
    txt = ["REFERENCE (all commissioning runs, 1% threshold)", R.groupby(["mode", "input", "update"])[["detection", "false_alarm"]].mean().round(3).to_string(), "",
           "DETECTION by hours of normal data", show("detection"), "", "MEAN FALSE ALARMS by hours", show("false_alarm"), "", "SHARE OF COMMISSIONING RUNS WITH FALSE ALARMS <= 2%", show("share_ok"), "",
           "HOURS UNTIL READY (inf = not within 24 h)", F.to_string(), "", f"DECISION BY THE RULE: {v}", "faster setups: " + (str(fast) if fast else "none"), f"total time {(time.time()-t0)/60:.1f} min"]
    txt = "\n".join(txt); open(a.out + "/summary.txt", "w").write(txt); print("\n" + txt)


if __name__ == "__main__":
    main()
