#!/usr/bin/env python3
"""PILOT: does a Kalman innovation help an LSTM fault detector when the plant moves to a NEW operating mode?

Train on mode 1, test on modes 2 and 3 (mode 1 test runs are the reference). Three inputs, five seeds:
  raw         z-scored measurements
  innovation  innovations of a fixed diagonal AR(1) Kalman filter fitted on mode 1
  detrended   measurement minus the mean of its previous 128 samples (a cheap control: level removal WITHOUT a Kalman filter)
Every model is tested in two situations:
  cold        nothing about the new mode enters the inputs (mode 1 mean and scale)
  recentred   the mean of each channel is replaced by the new mode's fault-free mean, as if the new operating point were known
False alarms are matched: each threshold gives 1% false alarms on fault-free calibration runs of the mode being tested.

RULE, FIXED BEFORE ANY RESULT (detection rate = mean over faults of post-onset samples detected, mean of modes 2 and 3):
  GO       innovation - raw >= 0.05 in BOTH situations, and higher in at least 4 of 5 seeds in both
  PARTIAL  only the cold situation passes (the gain disappears once the operating point is known)
  STOP     otherwise
  Warning if 'detrended' is as good as the innovation (within 0.02): then the Kalman filter itself is not what helps.
Usage: python pilot.py            full pilot        python pilot.py --smoke   two-minute test on the files that exist
"""
import argparse, glob, json, os, re, time
import numpy as np, pandas as pd, torch, torch.nn as nn

L, ONSET, FIRST = 64, 600, 191          # window; last fault-free sample index is ONSET; first scored sample (all inputs have full history)
KINDS = ["raw", "innovation", "detrended"]
ROOT = os.environ.get("KF_ROOT", ".")


# ---------------------------------------------------------------- inputs
def kalman_fit(Y):                       # Y: fault-free z-scored runs (n, T, C)
    y0, y1 = Y[:, :-1], Y[:, 1:]
    a = (y0 * y1).sum((0, 1)) / np.maximum((y0 ** 2).sum((0, 1)), 1e-12); q = (y1 - a * y0).var((0, 1))
    T = Y.shape[1] // 5 * 5; r = Y[:, :T].reshape(len(Y), -1, 5, Y.shape[2]).var(2).mean((0, 1))
    return a, np.maximum(q, 1e-10), r


def innovation(Y, a, q, r):
    E = np.empty_like(Y); x, P = Y[:, 0].copy(), np.full(Y.shape[2], 0.1)
    for k in range(Y.shape[1]):
        xm, Pm = a * x, a * a * P + q; K = Pm / (Pm + r)
        E[:, k] = Y[:, k] - xm; x = xm + K * E[:, k]; P = (1 - K) ** 2 * Pm + K * K * r
    return E


def detrend(Y, n=128):
    c = np.concatenate([np.zeros_like(Y[:, :1], dtype=np.float64), np.cumsum(Y, 1, dtype=np.float64)], 1); k = np.arange(Y.shape[1]); lo = np.maximum(k - n, 0)
    m = (c[:, k] - c[:, lo]) / np.maximum(k - lo, 1)[None, :, None]; m[:, 0] = Y[:, 0]
    return Y - m


def make(kind, X, mu, sd, kf):
    Y = (X - mu) / sd
    Z = Y if kind == "raw" else innovation(Y, *kf) if kind == "innovation" else detrend(Y)
    return np.clip(Z, -20, 20).astype(np.float32)


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(s, c, h):
        super().__init__(); s.l = nn.LSTM(c, h, 2, batch_first=True, dropout=0.3); s.d = nn.Dropout(0.3); s.o = nn.Linear(h, 1)
    def forward(s, x): return s.o(s.d(s.l(x)[0][:, -1])).squeeze(-1)


def windows(F, run, end):                # F on device (n, T, C)
    return F[run[:, None], end[:, None] + torch.arange(-L + 1, 1, device=F.device)]


def table(n, rng):                       # balanced (run, end, label); positives end 5 or more samples after the onset
    pos = np.array([(i, e) for i in range(n) for e in range(ONSET + 5, 1200, 8)]); neg = np.array([(i, e) for i in range(n) for e in range(FIRST, ONSET, 8)])
    m = min(len(pos), len(neg)); t = np.concatenate([pos[rng.permutation(len(pos))[:m]], neg[rng.permutation(len(neg))[:m]]])
    return t[:, 0], t[:, 1], np.r_[np.ones(m), np.zeros(m)].astype(np.float32)


def train(Ftr, Fva, seed, epochs, h, dev):
    rng = np.random.default_rng(20261223)    # the same windows for every input and seed
    tr, va = [[torch.as_tensor(v, device=dev) for v in table(len(F), rng)] for F in (Ftr, Fva)]
    torch.manual_seed(seed); net = Net(Ftr.shape[2], h).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2); bce = nn.BCEWithLogitsLoss(); g = torch.Generator().manual_seed(seed)
    best, state, wait = 9e9, None, 0
    for ep in range(epochs):
        net.train(); p = torch.randperm(len(tr[0]), generator=g).to(dev)
        for i in range(0, len(p), 512):
            j = p[i:i + 512]; opt.zero_grad(); loss = bce(net(windows(Ftr, tr[0][j], tr[1][j])), tr[2][j]); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad():
            v = np.average([bce(net(windows(Fva, va[0][i:i + 4096], va[1][i:i + 4096])), va[2][i:i + 4096]).item() for i in range(0, len(va[0]), 4096)],
                           weights=[len(va[0][i:i + 4096]) for i in range(0, len(va[0]), 4096)])
        sch.step(v)
        if v < best - 1e-4: best, state, wait, bep = v, {k: t.clone() for k, t in net.state_dict().items()}, 0, ep + 1
        else: wait += 1
        if wait >= 5: break
    net.load_state_dict(state); return net.eval(), best, bep


@torch.no_grad()
def score(net, Z, dev, bs):              # logits for samples FIRST..1199, shape (n, 1009)
    out = np.empty((len(Z), Z.shape[1] - FIRST), np.float32); ends = torch.arange(FIRST, Z.shape[1], device=dev)
    k = max(1, bs // len(ends))
    for i in range(0, len(Z), k):
        F = torch.as_tensor(Z[i:i + k], device=dev); r = torch.arange(len(F), device=dev).repeat_interleave(len(ends))
        out[i:i + k] = net(windows(F, r, ends.repeat(len(F)))).view(len(F), -1).cpu().numpy()
    return out


# ---------------------------------------------------------------- evaluation
def higher_quantile(x, p): x = np.sort(x); return x[min(len(x) - 1, int(np.ceil((len(x) + 1) * p)) - 1)]


def streak(b):                           # True where the current and the two previous samples are positive
    c = b.copy(); c[:, 1:] &= b[:, :-1]; c[:, 2:] &= b[:, :-2]; c[:, :2] = False; return c


def evaluate(Sc, St, ft, faults, thr_src):
    n = ONSET - FIRST + 1                 # samples FIRST..ONSET are fault free
    cal, nor, post = Sc[:, :n], St[:, :n], St[:, n:]
    thr = higher_quantile(cal.ravel(), 0.99)
    slide = lambda S: np.minimum(np.minimum(S[:, 2:], S[:, 1:-1]), S[:, :-2])     # score that three samples in a row all exceed
    thr_run = higher_quantile(slide(cal).max(1), 0.95)
    al = streak(St > thr_run); new = al[:, n:].copy(); new &= ~np.concatenate([al[:, n - 1:n], new[:, :-1]], 1)
    hit = new[:, :100].any(1); sn = np.sort(nor.ravel()); rows = []
    for f in faults:
        m = ft == f; p = post[m].ravel()
        auc = (np.searchsorted(sn, p, "left") + np.searchsorted(sn, p, "right")).mean() / (2 * len(sn))
        rows.append(dict(fault=f, detection=(p > thr).mean(), alarm100=hit[m].mean(), auc=auc))
    return rows, dict(false_alarm=(nor > thr).mean(), run_false_alarm=al[:, :n].any(1).mean(), false_alarm_mode1_threshold=(nor > thr_src).mean() if thr_src is not None else np.nan), thr


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=f"{ROOT}/data/raw/reinartz"); ap.add_argument("--out", default=f"{ROOT}/runs/pilot")
    ap.add_argument("--targets", type=int, nargs="+", default=[2, 3]); ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--hidden", type=int, default=128); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; bs = 32768 if dev == "cuda" else 4096
    have = {}
    for p in glob.glob(f"{a.data}/mode*_idv*.npz"):
        z = re.search(r"mode(\d)_idv(\d+)\.npz$", p)
        if z: have.setdefault(int(z[1]), {})[int(z[2])] = p
    if a.smoke: a.seeds, a.epochs, a.out = a.seeds[:1], 2, a.out + "_smoke"; a.targets = [m for m in a.targets if m in have]
    modes = [1] + a.targets
    if any(m not in have for m in modes): raise SystemExit(f"STOP: data for modes {modes} not complete yet. Found: " + str({m: len(v) for m, v in have.items()}))
    faults = sorted(set.intersection(*[set(have[m]) for m in modes]))
    if not a.smoke and len(faults) < 28: print(f"WARNING: only {len(faults)} of 28 faults are present in every mode: {faults}", flush=True)
    os.makedirs(a.out + "/models", exist_ok=True)

    D = {}
    for m in modes:
        X, f, r, sz = [], [], [], {}
        for k in faults:
            z = np.load(have[m][k]); X.append(z["X"][:, :, 1:].astype(np.float32)); r.append(z["runs"]); f.append(np.full(len(z["runs"]), k)); sz[k] = int(z["fault_size"])
        D[m] = dict(X=np.concatenate(X), f=np.concatenate(f), r=np.concatenate(r)); fr = D[m]["X"][:, :100].reshape(len(D[m]["f"]), -1)
        D[m]["info"] = dict(runs=len(fr), distinct_fault_free_parts=len(np.unique(fr, axis=0)), reduced_size_faults={k: s for k, s in sz.items() if s != 100})
        print(f"mode {m}: {D[m]['info']}", flush=True)
    # split by run NUMBER, so a random seed reused across faults can never sit on both sides
    ids = np.unique(D[1]["r"]); n = len(ids); cut = [ids[:n // 2], ids[n // 2:n * 6 // 10], ids[n * 6 // 10:n * 8 // 10], ids[n * 8 // 10:]]
    S1 = {k: np.isin(D[1]["r"], c) for k, c in zip(("train", "val", "cal", "test"), cut)}
    N = D[1]["X"][S1["train"]][:, :ONSET].astype(np.float64); mu, sd = N.mean((0, 1)), N.std((0, 1)); keep = sd > 1e-6 * np.maximum(1, np.abs(mu)); mu, sd = mu[keep], sd[keep]
    kf = kalman_fit((N[:, :, keep] - mu) / sd); del N
    for m in modes: D[m]["X"] = D[m]["X"][:, :, keep]
    print(f"{int(keep.sum())} of 53 channels vary in mode 1 and are used | {len(faults)} faults | device {dev}", flush=True)
    half = {m: np.unique(D[m]["r"]) for m in a.targets}
    part = {1: (S1["cal"], S1["test"])}
    for m in a.targets: c = np.isin(D[m]["r"], half[m][:len(half[m]) // 2]); part[m] = (c, ~c)
    muT = {m: D[m]["X"][part[m][0]][:, :ONSET].astype(np.float64).mean((0, 1)) for m in a.targets}
    json.dump(dict(args=vars(a), faults=faults, modes={m: D[m]["info"] for m in modes}, torch=torch.__version__,
                   shift_in_sd={m: np.abs((muT[m] - mu) / sd).round(2).tolist() for m in a.targets}), open(a.out + "/setup.json", "w"), indent=1, default=int)
    for m in a.targets: s = np.abs((muT[m] - mu) / sd); print(f"mode {m}: levels move by a median of {np.median(s):.1f} and at most {s.max():.0f} standard deviations of mode 1", flush=True)

    P, Q = [], []; t0 = time.time()
    for kind in KINDS:
        Z1 = make(kind, D[1]["X"], mu, sd, kf); Ftr, Fva = [torch.as_tensor(Z1[S1[k]], device=dev) for k in ("train", "val")]
        ZT = {(m, s): make(kind, D[m]["X"], mu if s == "cold" else muT[m], sd, kf) for m in a.targets for s in ("cold", "recentred")}
        for seed in a.seeds:
            done = f"{a.out}/{kind}_seed{seed}.json"
            if os.path.exists(done): o = json.load(open(done)); P += o["P"]; Q += o["Q"]; continue
            t = time.time(); net, vl, be = train(Ftr, Fva, seed, a.epochs, a.hidden, dev); torch.save(net.state_dict(), f"{a.out}/models/{kind}_seed{seed}.pt")
            p, q, thr_src = [], [], None
            for key, Z in {(1, "same mode"): Z1, **ZT}.items():
                m, sit = key; c, te = part[m]
                rows, nb, thr = evaluate(score(net, Z[c], dev, bs), score(net, Z[te], dev, bs), D[m]["f"][te], faults, thr_src)
                if m == 1: thr_src = thr
                tag = dict(input=kind, seed=seed, mode=m, situation=sit); p += [{**tag, **x} for x in rows]; q.append({**tag, **nb})
            json.dump(dict(P=p, Q=q, val_loss=vl, best_epoch=be), open(done, "w"), default=float); P += p; Q += q
            print(f"done {kind:10s} seed {seed}  val loss {vl:.3f} (epoch {be})  {time.time()-t:.0f} s", flush=True)
        del Z1, ZT, Ftr, Fva
    P, Q = pd.DataFrame(P), pd.DataFrame(Q); P.to_csv(a.out + "/per_fault.csv", index=False); Q.to_csv(a.out + "/false_alarms.csv", index=False)
    P["test"] = np.where(P["mode"] == 1, "mode 1", "new modes")
    G = P.groupby(["test", "situation", "input", "seed", "mode"])[["detection", "alarm100", "auc"]].mean().groupby(["test", "situation", "input", "seed"]).mean()
    txt = ["MEAN OVER SEEDS", G.groupby(level=[0, 1, 2]).mean().round(3).to_string(), "", "FALSE ALARMS (target 0.01)",
           Q.groupby(["mode", "situation", "input"])[["false_alarm", "run_false_alarm", "false_alarm_mode1_threshold"]].mean().round(3).to_string(), ""]
    if a.targets:
        ok, near = {}, {}
        for s in ("cold", "recentred"):
            g = G.loc[("new modes", s)]["detection"].unstack(0); d = g["innovation"] - g["raw"]; e = g["innovation"] - g["detrended"]
            ok[s] = d.mean() >= 0.05 and (d > 0).sum() >= min(4, len(d)); near[s] = e.mean() < 0.02
            txt.append(f"{s:10s} innovation - raw = {d.mean():+.3f}  per seed {d.round(3).tolist()}   innovation - detrended = {e.mean():+.3f}")
        v = "GO" if ok["cold"] and ok["recentred"] else "PARTIAL" if ok["cold"] else "STOP"
        txt += ["", f"DECISION BY THE RULE: {v}" + ("   (smoke test: ignore)" if a.smoke else "")]
        if v != "STOP" and any(near.values()): txt.append("WARNING: simple detrending is about as good, so the Kalman filter itself is not what helps.")
    txt.append(f"total time {(time.time()-t0)/60:.1f} min"); txt = "\n".join(txt); open(a.out + "/summary.txt", "w").write(txt); print("\n" + txt)


if __name__ == "__main__":
    main()
