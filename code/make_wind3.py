s = open("wind2.py").read()
def r(a, b):
    global s
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
r('"""TWO FOLLOW-UP TESTS', '"""CORRECTED EVENT SCORING (wind3): in farm A the publisher says status labels are to be ignored in event windows, so all rows of those windows are kept.\nTWO FOLLOW-UP TESTS')
r('d = d[d["status_type_id"] == 0]', 'tt = pd.to_datetime(d["time_stamp"]); d = d[(d["status_type_id"] == 0) | ((farm == "A") & (d["train_test"] != "train") & (tt >= event["start"]) & (tt <= event["end"]))]')
r('days=len(v), share=v.mean()', 'days=len(v), share=v.mean(), peak=v.max()')
r('runs/wind2', 'runs/wind3')
r('    txt = "\\n".join([f"used', '''    g = np.random.default_rng(2); X = []; hit = lambda q, c: q.loc["anomaly", c].to_numpy(float); fal = lambda q, c: q.loc["normal", c].to_numpy(float)
    auc = lambda u, v: ((u[:, None] > v).mean() + (u[:, None] == v).mean() / 2)
    for mod in ("ridge180_all", "auto180_all"):
        D = C[C["model"] == mod]; Q = {c: D.pivot_table(index=["label", "farm", "recording"], columns="policy", values=c, aggfunc="first").astype(float) for c in ("found", "peak")}; n1, n2 = len(Q["peak"].loc["anomaly"]), len(Q["peak"].loc["normal"]); I = [(g.integers(0, n1, n1), g.integers(0, n2, n2)) for _ in range(2000)]
        for p in POL:
            row = dict(model=mod, policy=p); u, v = hit(Q["peak"], p), fal(Q["peak"], p); u0, v0 = hit(Q["peak"], "fixed14"), fal(Q["peak"], "fixed14"); a1_, b1_, a0_, b0_ = hit(Q["found"], p), fal(Q["found"], p), hit(Q["found"], "fixed14"), fal(Q["found"], "fixed14")
            net = [(a1_[i].mean() - b1_[j].mean()) - (a0_[i].mean() - b0_[j].mean()) for i, j in I]; da = [auc(u[i], v[j]) - auc(u0[i], v0[j]) for i, j in I]; ci = lambda x: "[{:.2f}, {:.2f}]".format(*np.quantile(x, [.025, .975]))
            X.append(dict(row, AUC=round(auc(u, v), 3), net_minus_fixed14=ci(net), AUC_minus_fixed14=ci(da)))
    old = A[A["means"] == "old"].groupby(["model", "farm", "turbine", "hours"])[["false_alarm", "ok"]].mean().groupby(["model", "farm", "hours"]).mean(); fr = C[C["model"] == "ridge180_all"].groupby(["policy", "farm", "kind"])["found"].agg(["sum", "count"]).unstack("kind")
    extra = "\\n".join(["", "EXTRA (information): events, AUC does not depend on the 25% rule; 95% intervals", pd.DataFrame(X).to_string(index=False), "", "events found by farm, ridge180_all", fr.to_string(), "", "old means by farm, false alarms", s(old["false_alarm"].unstack("hours").reindex(MODELS, level=0)), "", "old means by farm, reliable", s(old["ok"].unstack("hours").reindex(MODELS, level=0)), ""]); open(a.out + "/extra.txt", "w").write(extra); print(extra)
    txt = "\\n".join([f"used''')
open("wind3.py", "w").write(s); print("wind3.py written")
