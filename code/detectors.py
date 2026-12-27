#!/usr/bin/env python3
"""IS THE SLOW ALARM LIMIT A PROPERTY OF ONE DETECTOR? Written 25 December 2026, before any of these detectors were scored on new modes.

Detectors, each tested in modes 2 to 6 with the usual limit (99% quantile of the new normal scores) and channel means from the same data:
  lstm         LSTM trained on mode 1 (pilot 2), for reference
  pca          PCA (T2 + SPE) fitted on normal data of mode 1
  pca_refit    PCA fitted again on the H hours of the new mode, as an engineer would do
  autoencoder  dense autoencoder on 64-sample windows, trained on normal data of mode 1
  lstm_multi   LSTM trained on all modes EXCEPT the tested one, each centred on its own mean
PREDICTIONS (each must hold in at least 4 of the 5 modes)
  D1  with 24 h of data, mean false alarms are at least 3% (target 1%)
  D2  with 7 days, fewer than 90% of the draws have false alarms of 2% or less
  D3  417 scores from one run give at least 3% false alarms, 417 random scores at most 1.5%
VERDICT  GENERAL if D1-D3 hold for all four other detectors | PARTLY for two or three | SPECIFIC for one or none
Separate question M: with all normal data, lstm_multi detects more than lstm in at least 4 of 5 modes.
DRIFT CHECK (no prediction): lstm detection when the means come from the first 6 h, the last 6 h, or all 30 h of ALL normal runs.
"""
import argparse, glob, json, os, re, time
import numpy as np, pandas as pd, torch, torch.nn as nn
import pilot as p1
from pilot import L, ONSET, FIRST, ROOT, higher_quantile

HOURS = {6: (1, 120), 24: (1, 480), 96: (4, 480), 168: (7, 480), 336: (14, 480)}


class AE(nn.Module):
    def __init__(s, c):
        super().__init__(); s.n = nn.Sequential(nn.Flatten(), nn.Linear(L * c, 256), nn.ReLU(), nn.Linear(256, 32), nn.ReLU(), nn.Linear(32, 256), nn.ReLU(), nn.Linear(256, L * c))
    def forward(s, x): return ((s.n(x) - x.flatten(1)) ** 2).mean(1)


def train_ae(F, V, seed, epochs, dev):   # F, V: fault-free z-scored runs (n, 600, C)
    torch.manual_seed(seed); net = AE(F.shape[2]).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3); g = torch.Generator().manual_seed(seed)
    tab = lambda X, st: [t.reshape(-1) for t in torch.meshgrid(torch.arange(len(X), device=dev), torch.arange(L - 1, ONSET, st, device=dev), indexing="ij")]
    r, e = tab(F, 4); vr, ve = tab(V, 8); best, state, wait = 9e9, None, 0
    for ep in range(epochs):
        p = torch.randperm(len(r), generator=g).to(dev)
        for i in range(0, len(p), 512): j = p[i:i + 512]; opt.zero_grad(); net(p1.windows(F, r[j], e[j])).mean().backward(); opt.step()
        with torch.no_grad(): v = float(torch.cat([net(p1.windows(V, vr[i:i + 8192], ve[i:i + 8192])) for i in range(0, len(vr), 8192)]).mean())
        if v < best - 1e-4: best, state, wait = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else: wait += 1
        if wait >= 3: break
    net.load_state_dict(state); return net.eval(), best


class Net:                               # LSTM or autoencoder: fixed after training, only the channel means change
    refit = False
    def __init__(s, net, sd, bs): s.net, s.sd, s.bs = net, sd, bs
    @torch.no_grad()
    def __call__(s, X, mean, e):
        Z = ((X - mean) / s.sd).clamp(-20, 20).float(); r = torch.arange(len(Z), device=Z.device).repeat_interleave(len(e)); q = e.repeat(len(Z))
        return torch.cat([s.net(p1.windows(Z, r[i:i + s.bs], q[i:i + s.bs])) for i in range(0, len(r), s.bs)]).view(len(Z), -1).cpu().numpy()


class PCA:
    def __init__(s, sd, refit): s.sd0, s.refit = sd, refit
    def fit(s, X):                       # X (n, T, C) fault-free
        Y = X.reshape(-1, X.shape[2]); m = Y.mean(0); n = len(Y); s.sd = ((n * Y.var(0, unbiased=False) + 60 * s.sd0 ** 2) / (n + 60)).sqrt() if s.refit else s.sd0
        Z = (Y - m) / s.sd; w, V = torch.linalg.eigh(Z.T @ Z / n); w, V = w.flip(0).clamp(min=1e-9), V.flip(1); k = int((w.cumsum(0) / w.sum() < 0.9).sum()) + 1
        s.w, s.V = w[:k], V[:, :k]; T, Q = s.parts(Z); s.lt, s.lq = T.quantile(0.99) if n < 1e6 else T[::20].quantile(0.99), Q.quantile(0.99) if n < 1e6 else Q[::20].quantile(0.99); return s
    def parts(s, Z): t = Z @ s.V; return (t * t / s.w).sum(-1), ((Z - t @ s.V.T) ** 2).sum(-1)
    def __call__(s, X, mean, e): T, Q = s.parts((X[:, e] - mean) / s.sd); return (T / s.lt + Q / s.lq).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=f"{ROOT}/data/raw/reinartz"); ap.add_argument("--models", default=f"{ROOT}/runs/pilot2"); ap.add_argument("--out", default=f"{ROOT}/runs/detectors")
    ap.add_argument("--targets", type=int, nargs="+", default=[2, 3, 4, 5, 6]); ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33]); ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--draws", type=int, default=40); ap.add_argument("--test_runs", type=int, default=8); ap.add_argument("--min_faults", type=int, default=20)
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; bs = 32768 if dev == "cuda" else 4096; os.makedirs(a.out, exist_ok=True); have = {}
    for p in glob.glob(f"{a.data}/mode*_idv*.npz"):
        z = re.search(r"mode(\d)_idv(\d+)\.npz$", p)
        if z: have.setdefault(int(z[1]), {})[int(z[2])] = p
    modes = [1] + a.targets; faults = sorted(set.intersection(*[set(have.get(m, {})) for m in modes]))
    if len(faults) < a.min_faults: raise SystemExit(f"STOP: only {len(faults)} faults are present in all modes. Send this to Claude.")
    D = {}
    for m in modes:
        X, f, r = [], [], []
        for k in faults: z = np.load(have[m][k]); X.append(z["X"][:, :, 1:].astype(np.float32)); r.append(z["runs"]); f.append(np.full(len(z["runs"]), k))
        D[m] = [np.concatenate(v) for v in (X, f, r)]
    X, f, r = D[1]; ids = np.unique(r); n = len(ids); s1 = {k: np.isin(r, c) for k, c in dict(train=ids[:n // 2], val=ids[n // 2:n * 6 // 10]).items()}
    N = X[s1["train"]][:, :ONSET].astype(np.float64); mu, sd = N.mean((0, 1)), N.std((0, 1)); keep = sd > 1e-6 * np.maximum(1, np.abs(mu)); mu, sd = mu[keep], sd[keep]; del N
    T = lambda v: torch.as_tensor(np.asarray(v, np.float64), device=dev); mu0, sd0 = T(mu), T(sd); G, half = {}, {1: (s1["train"], s1["val"])}; cen = {1: mu}
    for m in modes: D[m][0] = D[m][0][:, :, keep]
    for m in a.targets:                   # first half of the run numbers: normal data and multi-mode training; second half: test
        X, f, r = D[m]; ids = np.unique(r); c = ids[:len(ids) // 2]; com = np.isin(r, c); te = np.zeros(len(r), bool)
        for k in faults: te[np.where((f == k) & ~com)[0][:a.test_runs]] = True
        half[m] = (np.isin(r, c[:-max(1, len(c) // 8)]), np.isin(r, c[-max(1, len(c) // 8):])); cen[m] = X[com][:, :ONSET].astype(np.float64).mean((0, 1)); G[m] = (com, te)
    print(f"{len(faults)} faults | {int(keep.sum())} channels | {a.draws} draws | modes {a.targets} | device {dev}", flush=True)
    Zf = lambda m, i: ((D[m][0][half[m][i]] - cen[m]) / sd).clip(-20, 20).astype(np.float32); on = lambda v: torch.as_tensor(v, device=dev)
    ends = torch.arange(FIRST, 1200, 4, device=dev); nn_ = int((ends < ONSET).sum()); post = (ends > ONSET).cpu().numpy(); all_e = torch.arange(L - 1, ONSET, device=dev); C1 = int(keep.sum()); t0 = time.time(); aes = {}
    RA, RB, RF, RD = [], [], [], []
    for name in ("lstm", "pca", "pca_refit", "autoencoder", "lstm_multi"):
        for m in a.targets:
            com, te = G[m]; tf = D[m][1][te]; C = test = None
            for seed in (a.seeds if name not in ("pca", "pca_refit") else [0]):
                done = f"{a.out}/{name}_mode{m}_seed{seed}.json"
                if os.path.exists(done):
                    for R, o in zip((RA, RB, RF, RD), json.load(open(done))): R += o
                    continue
                t = time.time(); tag = dict(detector=name, mode=m, seed=seed); a_, b_, f_, d_ = [], [], [], []
                if name in ("lstm", "lstm_multi"):
                    if name == "lstm": net = p1.Net(C1, a.hidden).to(dev); net.load_state_dict(torch.load(f"{a.models}/raw_seed{seed}.pt", map_location=dev)); net.eval()
                    else: src = [q for q in modes if q != m]; net = p1.train(on(np.concatenate([Zf(q, 0) for q in src])), on(np.concatenate([Zf(q, 1) for q in src])), seed, a.epochs, a.hidden, dev)[0]
                    det = Net(net, sd0, bs)
                elif name == "autoencoder":
                    if seed not in aes: aes[seed] = train_ae(on(Zf(1, 0)[:, :ONSET]), on(Zf(1, 1)[:, :ONSET]), seed, a.epochs, dev)[0]
                    det = Net(aes[seed], sd0, bs)
                else: det = PCA(sd0, name == "pca_refit"); det.fit(T(D[1][0][s1["train"]][::2, :ONSET]))
                if C is None: C = T(D[m][0][com][:, :ONSET]); test = T(D[m][0][te]); full_mean = C.mean((0, 1))
                if det.refit: det.fit(C[::2])
                SC = det(C, full_mean, all_e); full = det(test, full_mean, ends); w = SC.shape[1]; rng = np.random.default_rng(20261226 + m)
                rate = lambda S, th: float(np.mean([(S[tf == k][:, post] > th).mean() for k in faults])); far = lambda S, th: float((S[:, :nn_] > th).mean()); fair = lambda S: rate(S, higher_quantile(S[:, :nn_].ravel(), 0.99))
                f_.append(dict(**tag, detection=fair(full)))
                if name == "lstm":
                    for lab, part in (("first 6 h", C[:, :120]), ("last 6 h", C[:, -120:]), ("all 30 h", C)): d_.append(dict(**tag, means_from=lab, detection=fair(det(test, part.mean((0, 1)), ends))))
                for d in range(a.draws):
                    o = rng.permutation(len(C)); q = 417
                    a_ += [dict(**tag, way=k, false_alarm=far(full, higher_quantile(v, 0.99))) for k, v in dict(one_run=SC[o[0], :q], random=SC[rng.integers(0, len(C), q), rng.integers(0, w, q)]).items()]
                    for H, (nr, h) in HOURS.items():
                        c = C[on(np.resize(o, nr) if nr > len(o) else o[:nr])][:, :h]; mean = c.mean((0, 1))
                        if det.refit: det.fit(c)
                        th = higher_quantile(det(c, mean, torch.arange(L - 1, h, device=dev)).ravel(), 0.99); S = det(test, mean, ends); b_.append(dict(**tag, hours=H, false_alarm=far(S, th), perfect=fair(S)))
                    if det.refit: det.fit(C[::2])
                json.dump([a_, b_, f_, d_], open(done, "w")); RA += a_; RB += b_; RF += f_; RD += d_; print(f"done {name:11s} mode {m} seed {seed:2d}  {time.time()-t:.0f} s", flush=True)
    A, B, R, Dr = map(pd.DataFrame, (RA, RB, RF, RD))
    for k, v in dict(partA=A, partB=B, reference=R, drift=Dr).items(): v.to_csv(f"{a.out}/{k}.csv", index=False)
    B["ok"] = B["false_alarm"] <= 0.02; order = ["lstm", "pca", "pca_refit", "autoencoder", "lstm_multi"]; pv = lambda d, v, c, x="mode": d.pivot_table(index=["detector", x] if x != "detector" else x, columns=c, values=v).reindex(order, level=0).round(3).to_string()
    ref = R.pivot_table(index="detector", columns="mode", values="detection").reindex(order); wa = A.pivot_table(index=["detector", "mode"], columns="way", values="false_alarm"); need = max(1, len(a.targets) - 1); lines, good = [], 0
    for k in order:
        b = B[B["detector"] == k]; x = [b[b["hours"] == 24].groupby("mode")["false_alarm"].mean() >= 0.03, b[b["hours"] == 168].groupby("mode")["ok"].mean() < 0.9, (wa.loc[k]["one_run"] >= 0.03) & (wa.loc[k]["random"] <= 0.015)]
        c = [int(v.sum()) for v in x]; h = all(v >= need for v in c); good += h and k != "lstm"; lines.append(f"  {k:12s} D1 {c[0]}/{len(a.targets)}  D2 {c[1]}/{len(a.targets)}  D3 {c[2]}/{len(a.targets)}   {'holds' if h else 'DOES NOT HOLD'}")
    better = int((ref.loc["lstm_multi"] > ref.loc["lstm"]).sum())
    txt = ["DETECTION with all normal data and a perfect 1% limit", ref.round(3).to_string(), "", "FALSE ALARMS by hours of normal data (target 0.01)", pv(B, "false_alarm", "hours"), "", "SHARE OF DRAWS WITH FALSE ALARMS <= 2%", pv(B, "ok", "hours"), "",
           "DETECTION with a perfect 1% limit, by hours used for the update", pv(B, "perfect", "hours"), "", "FALSE ALARMS from 417 scores", wa.reindex(order, level=0).round(3).to_string(), "", "DRIFT CHECK, lstm", Dr.pivot_table(index="mode", columns="means_from", values="detection").round(3).to_string(), "",
           f"PREDICTIONS (needed: {need} of {len(a.targets)} modes)", *lines, f"  M  lstm_multi beats lstm in {better}/{len(a.targets)} modes: {'yes' if better >= need else 'NO'}", "", "VERDICT: " + ("GENERAL" if good == 4 else "PARTLY" if good >= 2 else "SPECIFIC"), f"total time {(time.time()-t0)/60:.1f} min"]
    txt = "\n".join(txt); open(a.out + "/summary.txt", "w").write(txt); print("\n" + txt)


if __name__ == "__main__":
    main()
