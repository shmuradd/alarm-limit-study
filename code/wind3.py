#!/usr/bin/env python3
"""CORRECTED EVENT SCORING (wind3): in farm A the publisher says status labels are to be ignored in event windows, so all rows of those windows are kept.
TWO FOLLOW-UP TESTS on the 36 wind turbines (CARE to Compare). Written 25 December 2026, after the first turbine results (runs/wind) were known.
The normal data are therefore not fresh. The fault events have never been scored before.

TEST A: do the unreliable limits come from a weak detector?  Fit on 180 days of normal operation (reference: 60), same evaluation data for all.
  ridge60_max   the first study's detector: each sensor from the others, largest residual      ridge180_max   the same, fitted on 180 days
  ridge180_top  largest residual of the 20 best predicted sensors only                         ridge180_all   mean square over all residuals
  auto180_all   autoencoder, mean square over all residuals
  Each with sensor means taken from the H new hours (new) or kept from the fit (old). H = 24, 168, 336, 672 h; test = the next 672 h; 10 starts.
  A1  24 h: mean false alarms at least 3%     A2  336 h: fewer than 90% of limits reliable (false alarms at most 2%)
  ROBUST if A1 and A2 both hold for all 10 variants, MOSTLY for 7 to 9, else NOT ROBUST.
TEST B: does a limit that is renewed every day help, without hiding faults?  Detector ridge180_all (auto180_all for information).
  Policies: fixed1 / fixed14 (means and limit from the first 1 / 14 days, then kept), growing (every day from all data so far), rolling28 (last 28 days).
  False alarms: days 15 to 70 after the start, 10 starts per recording. Faults: start 56 operating days before the event window; an event is found if
  on at least one day in the window 25% or more of the scores are above the limit. The windows of the normal recordings give the false finds.
  WORKS  if growing or rolling28 gives reliable limits in at least 90% of cases, HELPS if it at least halves the mean false alarms of fixed14;
  both only if (faults found minus false finds) is at most 10 points below fixed14. Otherwise NO GAIN.
All means: recordings within a turbine first, then turbines. INCOMPLETE if fewer than 90 recordings or 36 turbines can be used.
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import argparse, re, time, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd, torch, torch.nn as nn

ROOT = os.environ.get("KF_ROOT", "."); DAY = 144; F60, F180 = 60 * DAY, 180 * DAY; HOURS = [24, 168, 336, 672]; TEST = 28 * DAY
MODELS = ["ridge60_max", "ridge180_max", "ridge180_top", "ridge180_all", "auto180_all"]; POL = ["fixed1", "fixed14", "growing", "rolling28"]


def limit(x): x = np.sort(x); return x[min(len(x), int(np.ceil((len(x) + 1) * 0.99))) - 1]


def table(z, farm, kind, need):
    n = next(n for n in z.namelist() if f"Wind Farm {farm}/" in n and n.endswith(kind)); d = pd.read_csv(z.open(n), sep=";", encoding="latin-1")
    if not need <= set(d.columns): raise SystemExit(f"STOP: unexpected columns in {n}: {list(d.columns)}. Send this to Claude.")
    return d


def ridge(X, n):
    m, s = X[:n].mean(0), X[:n].std(0) + 1e-9; Z = (X - m) / s; P = np.linalg.inv(Z[:n].T @ Z[:n] / n + 1e-3 * np.eye(Z.shape[1])); return Z @ (P / np.diag(P))


def auto(X, n, seed=1, epochs=30):
    torch.manual_seed(seed); torch.set_num_threads(1); m, s = X[:n].mean(0), X[:n].std(0) + 1e-9; Z = torch.from_numpy(np.clip((X - m) / s, -20, 20).astype("float32")); c = Z.shape[1]; k = max(4, c // 8)
    net = nn.Sequential(nn.Linear(c, 128), nn.ReLU(), nn.Linear(128, k), nn.ReLU(), nn.Linear(k, 128), nn.ReLU(), nn.Linear(128, c)); opt = torch.optim.Adam(net.parameters(), 1e-3); a = n * 4 // 5; g = np.random.default_rng(seed); best, st, wait = 9e9, None, 0
    for _ in range(epochs):
        p = g.permutation(a)
        for i in range(0, a, 256): x = Z[p[i:i + 256]]; opt.zero_grad(); ((net(x) - x) ** 2).mean().backward(); opt.step()
        with torch.no_grad(): v = float(((net(Z[a:n]) - Z[a:n]) ** 2).mean())
        if v < best - 1e-4: best, st, wait = v, {q: t.clone() for q, t in net.state_dict().items()}, 0
        else: wait += 1
        if wait >= 4: break
    net.load_state_dict(st)
    with torch.no_grad(): return (Z - net(Z)).numpy().astype(float)


class All:
    """Mean square of the re-centred residuals, computed quickly for changing means."""
    def __init__(s, F): s.F, s.q = F, (F * F).sum(1)
    def score(s, m, a, b): return (s.q[a:b] - 2 * s.F[a:b] @ m + m @ m) / s.F.shape[1]


def policy(D, s, first, last, name):
    """Share of scores above the limit on each day first..last-1 (days counted from the start s)."""
    out = []; fix = {"fixed1": 1, "fixed14": 14}.get(name)
    if fix: m = D.F[s:s + fix * DAY].mean(0); x = limit(D.score(m, s, s + fix * DAY))
    for d in range(first, last):
        a, b = s + d * DAY, min(s + (d + 1) * DAY, len(D.F))
        if b <= a: break
        if not fix: lo = s if name == "growing" else max(s, a - 28 * DAY); m = D.F[lo:a].mean(0); x = limit(D.score(m, lo, a))
        out.append((D.score(m, a, b) > x).mean())
    return np.array(out)


def one(path, name, skip, event, draws):
    farm, num = re.search(r"Wind Farm (\w)/datasets/(\d+)\.csv", name).groups(); z = zipfile.ZipFile(path); head = pd.read_csv(z.open(name), sep=";", nrows=0).columns
    cols = [c for c in head if c.endswith("_avg") and c[:-4] not in skip]; meta = ["time_stamp", "asset_id", "train_test", "status_type_id"]
    d = pd.read_csv(z.open(name), sep=";", usecols=meta + cols, dtype={c: "float32" for c in cols}); info = dict(farm=farm, turbine=f"{farm}{d['asset_id'].iloc[0]}", recording=int(num)); tt = pd.to_datetime(d["time_stamp"]); d = d[(d["status_type_id"] == 0) | ((farm == "A") & (d["train_test"] != "train") & (tt >= event["start"]) & (tt <= event["end"]))]
    T = pd.to_datetime(d["time_stamp"]).to_numpy(); N = int((d["train_test"] == "train").sum()); a = d[cols].iloc[:F60]; keep = [c for c in cols if a[c].isna().mean() < 0.05 and a[c].nunique() >= 50 and a[c].std() > 1e-6]; X = d[keep].ffill().bfill().to_numpy(float)
    if N - F180 < 42 * DAY + TEST or len(keep) < 5: return info, None, None, None
    n0 = F180 * 4 // 5; R0 = ridge(X[:F180], n0); top = np.argsort((R0[n0:] ** 2).mean(0) / ((X[n0:F180] - X[:n0].mean(0)) / (X[:n0].std(0) + 1e-9)).var(0))[:20]; Q = {}
    for k, (R, n) in {"60": (ridge(X, F60), F60), "180": (ridge(X, F180), F180), "auto": (auto(X, F180), F180)}.items(): m = R[:n].mean(0); Q[k] = ((R - m) / np.maximum(R[:n].std(0), 0.01))[F180:]
    use = {"ridge60_max": Q["60"], "ridge180_max": Q["180"], "ridge180_top": Q["180"][:, top], "ridge180_all": All(Q["180"]), "auto180_all": All(Q["auto"])}; N -= F180; T = T[F180:]; r = np.random.default_rng([20261231, ord(farm), int(num)]); A, B, C = [], [], []
    for k, s in enumerate(r.integers(0, N - 28 * DAY - TEST, draws)):
        for mod, D in use.items():
            sc = D.score if isinstance(D, All) else (lambda m, a, b, D=D: np.abs(D[a:b] - m).max(1)); F = D.F if isinstance(D, All) else D
            for H in HOURS:
                h = H * 6
                for c in ("new", "old"): m = F[s:s + h].mean(0) if c == "new" else np.zeros(F.shape[1]); S = sc(m, s, s + h + TEST); A.append(dict(info, model=mod, means=c, draw=k, hours=H, false_alarm=(S[h:] > limit(S[:h])).mean()))
    for k, s in enumerate(r.integers(0, N - 70 * DAY, draws) if N > 71 * DAY else []):
        for mod in ("ridge180_all", "auto180_all"): B += [dict(info, model=mod, draw=k, policy=p, false_alarm=policy(use[mod], s, 14, 70, p).mean()) for p in POL]
    i, j = np.searchsorted(T, np.datetime64(event["start"])), np.searchsorted(T, np.datetime64(event["end"]), side="right"); s = i - 56 * DAY
    if s >= 0 and j - i >= DAY // 2:
        for mod in ("ridge180_all", "auto180_all"):
            for p in POL: v = policy(All(use[mod].F[:j]), s, 56, 56 + int(np.ceil((j - i) / DAY)), p); C.append(dict(info, model=mod, label=event["label"], policy=p, found=bool((v >= 0.25).any()), days=len(v), share=v.mean(), peak=v.max()))
    return info, A, B, C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--zip", default=f"{ROOT}/data/raw/care/care.zip"); ap.add_argument("--out", default=f"{ROOT}/runs/wind3"); ap.add_argument("--draws", type=int, default=10); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); z = zipfile.ZipFile(a.zip); names = sorted(n for n in z.namelist() if "/datasets/" in n and n.endswith(".csv")); skip, ev = {}, {}
    for f in "ABC":
        d = table(z, f, "feature_description.csv", {"sensor_name", "is_angle", "is_counter"}); yes = lambda c: d[c].astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"]); skip[f] = set(d["sensor_name"][yes("is_angle") | yes("is_counter")])
        for _, e in table(z, f, "event_info.csv", {"event_id", "event_label", "event_start", "event_end"}).iterrows(): ev[(f, int(e["event_id"]))] = dict(label=str(e["event_label"]).strip().lower(), start=pd.to_datetime(e["event_start"]), end=pd.to_datetime(e["event_end"]))
    key = {n: (n.split("Wind Farm ")[1][0], int(re.search(r"(\d+)\.csv", n)[1])) for n in names}; miss = [k for k in key.values() if k not in ev]; labels = pd.Series([ev[k]["label"] for k in key.values() if k in ev]).value_counts().to_dict(); print(f"{len(names)} recordings | events {labels}", flush=True)
    if miss or not set(labels) <= {"anomaly", "normal"}: raise SystemExit(f"STOP: events do not match the recordings {miss[:5]} {labels}. Send this to Claude.")
    A, B, C, used = [], [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = {ex.submit(one, a.zip, n, skip[key[n][0]], ev[key[n]], a.draws): n for n in names}
        for i, j in enumerate(as_completed(jobs), 1):
            try: info, x, y, w = j.result()
            except Exception as e: print(f"{i}/{len(names)} PROBLEM {jobs[j][-22:]}: {type(e).__name__} {e}", flush=True); continue
            print(f"{i}/{len(names)} turbine {info['turbine']} recording {info['recording']}{'' if x else '  NOT USED'}{'' if w else '  event not scored'}  {time.time()-t0:.0f} s", flush=True)
            if x: A += x; B += y; C += w; used.append(info)
    A, B, C = map(pd.DataFrame, (A, B, C)); A["ok"], B["ok"] = A["false_alarm"] <= 0.02, B["false_alarm"] <= 0.02; [v.sort_values(["farm", "recording"], kind="stable").to_csv(f"{a.out}/{k}.csv", index=False) for k, v in dict(testA=A, testB=B, events=C).items()]
    nt = A["turbine"].nunique(); full = len(used) >= 90 and nt == 36; mean = lambda D, by: D.groupby(by + ["turbine", "recording"])[["false_alarm", "ok"]].mean().groupby(by + ["turbine"]).mean().groupby(by).mean(); s = lambda x: x.round(3).to_string()
    a1 = mean(A, ["model", "means", "hours"]); f, o = [a1[c].unstack("hours").reindex(pd.MultiIndex.from_product([MODELS, ["new", "old"]])) for c in ("false_alarm", "ok")]; good = (f[24] >= 0.03) & (o[336] < 0.9); n = int(good.sum()); va = "ROBUST" if n == 10 else "MOSTLY" if n >= 7 else "NOT ROBUST"
    b1 = mean(B, ["model", "policy"]); C["kind"] = C["label"].map({"anomaly": "faults", "normal": "false finds"}); e1 = C.groupby(["model", "policy", "kind"])["found"].mean().unstack(); e1["difference"] = e1["faults"] - e1["false finds"]; tb = b1.join(e1); cnt = C[(C["model"] == "ridge180_all") & (C["policy"] == "fixed1")]["kind"].value_counts().to_dict()
    P = tb.loc["ridge180_all"]; safe = {p: P.loc[p, "difference"] >= P.loc["fixed14", "difference"] - 0.10 for p in ("growing", "rolling28")}; w1 = [p for p in safe if safe[p] and P.loc[p, "ok"] >= 0.9]; w2 = [p for p in safe if safe[p] and P.loc[p, "false_alarm"] <= P.loc["fixed14", "false_alarm"] / 2]; vb = f"WORKS ({', '.join(w1)})" if w1 else f"HELPS ({', '.join(w2)})" if w2 else "NO GAIN"
    farm = A[(A["means"] == "new")].groupby(["model", "farm", "turbine", "hours"])["false_alarm"].mean().groupby(["model", "farm", "hours"]).mean().unstack("hours").reindex(MODELS, level=0)
    g = np.random.default_rng(2); X = []; hit = lambda q, c: q.loc["anomaly", c].to_numpy(float); fal = lambda q, c: q.loc["normal", c].to_numpy(float)
    auc = lambda u, v: ((u[:, None] > v).mean() + (u[:, None] == v).mean() / 2)
    for mod in ("ridge180_all", "auto180_all"):
        D = C[C["model"] == mod]; Q = {c: D.pivot_table(index=["label", "farm", "recording"], columns="policy", values=c, aggfunc="first").astype(float) for c in ("found", "peak")}; n1, n2 = len(Q["peak"].loc["anomaly"]), len(Q["peak"].loc["normal"]); I = [(g.integers(0, n1, n1), g.integers(0, n2, n2)) for _ in range(2000)]
        for p in POL:
            row = dict(model=mod, policy=p); u, v = hit(Q["peak"], p), fal(Q["peak"], p); u0, v0 = hit(Q["peak"], "fixed14"), fal(Q["peak"], "fixed14"); a1_, b1_, a0_, b0_ = hit(Q["found"], p), fal(Q["found"], p), hit(Q["found"], "fixed14"), fal(Q["found"], "fixed14")
            net = [(a1_[i].mean() - b1_[j].mean()) - (a0_[i].mean() - b0_[j].mean()) for i, j in I]; da = [auc(u[i], v[j]) - auc(u0[i], v0[j]) for i, j in I]; ci = lambda x: "[{:.2f}, {:.2f}]".format(*np.quantile(x, [.025, .975]))
            X.append(dict(row, AUC=round(auc(u, v), 3), net_minus_fixed14=ci(net), AUC_minus_fixed14=ci(da)))
    old = A[A["means"] == "old"].groupby(["model", "farm", "turbine", "hours"])[["false_alarm", "ok"]].mean().groupby(["model", "farm", "hours"]).mean(); fr = C[C["model"] == "ridge180_all"].groupby(["policy", "farm", "kind"])["found"].agg(["sum", "count"]).unstack("kind")
    extra = "\n".join(["", "EXTRA (information): events, AUC does not depend on the 25% rule; 95% intervals", pd.DataFrame(X).to_string(index=False), "", "events found by farm, ridge180_all", fr.to_string(), "", "old means by farm, false alarms", s(old["false_alarm"].unstack("hours").reindex(MODELS, level=0)), "", "old means by farm, reliable", s(old["ok"].unstack("hours").reindex(MODELS, level=0)), ""]); open(a.out + "/extra.txt", "w").write(extra); print(extra)
    txt = "\n".join([f"used {len(used)} recordings, {nt} turbines", "", "TEST A: FALSE ALARMS in the next 672 h, by hours of normal data (target 0.01)", s(f), "", "TEST A: SHARE OF RELIABLE LIMITS", s(o), "", "TEST A BY FARM, new means, false alarms", s(farm), "", f"TEST B: false alarms and reliable share over days 15 to 70; events found ({cnt})", s(tb.reindex(pd.MultiIndex.from_product([["ridge180_all", "auto180_all"], POL]))), "",
        f"A1 and A2 hold for {n} of 10 variants", "TEST A: UNRELIABLE LIMITS ARE " + (va if full else "INCOMPLETE"), "TEST B: RENEWING THE LIMIT " + (vb if full else "INCOMPLETE"), f"total time {(time.time()-t0)/60:.1f} min"]); open(a.out + "/summary.txt", "w").write(txt); print("\n" + txt)


if __name__ == "__main__":
    main()

