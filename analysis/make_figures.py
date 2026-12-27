"""Draws all figures of the paper from the stored result files. Usage: python make_figures.py RUNS_FOLDER PIPELINE_RESULTS_FOLDER"""
import sys, numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import beta
R, P = sys.argv[1], sys.argv[2]
INK, SOFT, GRID = "#0b0b0b", "#52514e", "#e1e0d9"; C = ["#2a78d6", "#eb6834", "#1baf7a"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": SOFT, "axes.linewidth": .7, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left", "xtick.color": SOFT, "ytick.color": SOFT, "axes.labelcolor": INK, "text.color": INK, "legend.frameon": False, "pdf.fonttype": 42})
def save(f, n): f.savefig(f"figures/{n}.pdf", bbox_inches="tight"); f.savefig(f"figures/{n}.png", dpi=300, bbox_inches="tight"); plt.close(f)
w = pd.read_csv(f"{R}/wind/draws.csv"); T = w.groupby(["kind", "farm", "turbine", "recording", "weight", "hours"])[["false_alarm", "ok"]].mean().groupby(["kind", "farm", "turbine", "weight", "hours"]).mean(); W = T.loc["main"]
tep = pd.read_csv(f"{R}/detectors/partB.csv"); tep["ok"] = tep.false_alarm <= .02; pip = pd.read_csv(f"{P}/partB.csv"); met = pd.read_csv(f"{R}/metro/partB.csv")

# 1 design
f, a = plt.subplots(figsize=(6.6, 1.7)); a.axis("off"); a.set_xlim(0, 100); a.set_ylim(0, 10); z = dict(ha="center", va="center", fontsize=8)
for x, l, c in ((0, 25, "#cfcec6"), (32, 17, C[0]), (49, 51, C[1])): a.add_patch(plt.Rectangle((x, 4), l, 2.8, fc=c, ec="none"))
a.text(12.5, 5.4, "Earlier normal data:\nfit the detector once", **z); a.text(40.5, 5.4, "H hours", color="white", weight="bold", **z); a.text(74.5, 5.4, "Later normal data", color="white", weight="bold", **z)
a.plot([32, 32], [3.2, 7.8], color=INK, lw=1); a.text(32, 8.6, "random starting point", **z); a.text(37, 1.4, "set the channel means\nand the alarm limit", color=SOFT, **z); a.text(76, 1.4, "count false alarms (target 1%); the limit is\nreliable if at most 2% of the scores exceed it", color=SOFT, **z); save(f, "fig1_design")

# 2 heat map of reliable shares, simulated plants
names = {"lstm": "LSTM, one mode", "lstm_multi": "LSTM, several modes", "autoencoder": "Autoencoder", "pca": "PCA", "pca_refit": "PCA, refitted"}; pn = {"sigma": "Residual, no memory", "ewma": "Residual, EWMA", "cusum": "Residual, CUSUM", "pca": "PCA", "ae": "Autoencoder"}
cm = LinearSegmentedColormap.from_list("b", ["#f3f7fd", "#86b6ef", "#1c5cab"]); f, A = plt.subplots(2, 3, figsize=(6.6, 4.1), sharey="row", layout="constrained")
for r, (d, nm, tag, ml) in enumerate(((tep, names, "Tennessee Eastman", ["2", "3", "4", "5", "6"]), (pip, pn, "Gas pipeline", ["1", "2", "3", "4", "5"]))):
    for c, H in enumerate((24, 168, 336)):
        M = d[d.hours == H].groupby(["detector", "mode"]).ok.mean().unstack().reindex(nm).to_numpy(); a = A[r, c]; a.pcolormesh(M, cmap=cm, vmin=0, vmax=1, edgecolors="white", linewidth=1.5)
        for i in range(5):
            for j in range(5): v = M[i, j]; a.text(j + .5, i + .5, f"{100*v:.0f}", ha="center", va="center", color="white" if v > .6 else INK, weight="bold" if v >= .9 else "normal", fontsize=8); (v >= .9) and a.add_patch(plt.Rectangle((j + .06, i + .06), .88, .88, fill=False, ec=C[1], lw=1.8))
        a.invert_yaxis(); a.set_xticks(np.arange(5) + .5, ml); a.set_yticks(np.arange(5) + .5, list(nm.values())); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]; a.set_title(f"{tag}\n{H//24} day{'s' if H > 24 else ''}"); r and a.set_xlabel("New operating mode")
save(f, "fig2_heatmap")

# 3 real machines: reliable share and false alarms
f, A = plt.subplots(1, 2, figsize=(6.6, 2.9), layout="constrained"); Hs = [24, 96, 168, 336, 672, 1344]; d = [h / 24 for h in Hs]; m1 = met[met.detector == "ewma 1"].groupby("hours")[["false_alarm", "ok"]].mean().loc[[24, 96, 168, 336]]
n = np.array(Hs) * 6; k = np.minimum(n, np.ceil((n + 1) * .99)).astype(int)
for a, c, y in zip(A, ("ok", "false_alarm"), ("Limits that are reliable (%)", "Mean false alarms (%)")):
    for F, col, mk in zip("ABC", C, "os^"): a.plot(d, 100 * W[c].xs(1.0, level="weight").unstack("hours").groupby("farm").mean().loc[F, Hs], color=col, marker=mk, ms=5, lw=1.8, label=f"Wind farm {F}")
    a.plot([1, 4, 7, 14], 100 * m1[c], color=INK, marker="D", ms=4, lw=1.4, ls="--", label="Compressor"); a.set_xscale("log"); a.set_xticks(d, ["1", "4", "7", "14", "28", "56"]); a.minorticks_off(); a.set_xlabel("Days of normal data"); a.set_ylabel(y); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
A[0].plot(d, 100 * beta.cdf(.02, n + 1 - k, k), color="#898781", lw=1.4, ls=":", label="If scores were independent"); A[0].set_ylim(0, 104); A[1].axhline(1, color="#898781", lw=1.2, ls=":"); A[1].set_ylim(0, 48)
A[0].set_title("a"); A[1].set_title("b"); f.legend(*A[0].get_legend_handles_labels(), loc="outside lower center", ncol=3); save(f, "fig3_real")

# 4 consecutive against random scores
rows = []; q = pd.read_csv(f"{R}/detectors/partA.csv").groupby(["detector", "way"]).false_alarm.mean().unstack(); rows += [("Tennessee Eastman: " + names[k], q.loc[k, "one_run"], q.loc[k, "random"]) for k in names]
q = pd.read_csv(f"{P}/partA.csv").groupby(["detector", "way"]).false_alarm.mean().unstack(); rows += [("Pipeline: " + pn[k], q.loc[k, "one_day"], q.loc[k, "random"]) for k in pn]
q = pd.read_csv(f"{R}/metro/partA.csv").groupby(["detector", "way"]).false_alarm.mean().unstack(); rows += [("Compressor: " + l, q.loc[k, "one_day"], q.loc[k, "random"]) for k, l in (("ewma 1", "no memory"), ("ewma 0.05", "EWMA, weight 0.05"), ("pca", "PCA"), ("autoencoder", "Autoencoder"))]
q = T.drop("main").false_alarm.groupby(["farm", "weight", "kind"]).mean().unstack(); rows += [(f"Wind farm {F}: no memory", q.loc[(F, 1.0), "one_day"], q.loc[(F, 1.0), "random"]) for F in "ABC"]
f, a = plt.subplots(figsize=(6.6, 4.0)); y = np.arange(len(rows))[::-1]
for i, (l, u, v) in zip(y, rows): a.plot([100 * v, 100 * u], [i, i], color="#c3c2b7", lw=1.6, zorder=1)
a.scatter([100 * r[2] for r in rows], y, color=C[0], s=30, zorder=2, label="Scores from random times"); a.scatter([100 * r[1] for r in rows], y, color=C[1], marker="s", s=28, zorder=2, label="The same number of consecutive scores"); a.set_yticks(y, [r[0] for r in rows]); a.tick_params(axis="y", length=0, labelcolor=INK)
a.set_xscale("log"); a.set_xticks([.5, 1, 2, 5, 10, 20, 40], ["0.5", "1", "2", "5", "10", "20", "40"]); a.minorticks_off(); a.axvline(1, color="#898781", ls=":", lw=1.2, zorder=0); a.set_xlabel("False alarms (%), logarithmic scale; dotted line: target"); a.grid(axis="x", color=GRID, lw=.6); a.set_axisbelow(True); a.legend(loc="lower center", bbox_to_anchor=(.35, 1), ncol=2); save(f, "fig4_consecutive")

# 5 memory
f, A = plt.subplots(1, 2, figsize=(6.6, 2.8), layout="constrained", sharey=True); ws = [1, .5, .2, .1, .05, .02]; ramp = {24: "#86b6ef", 168: "#2a78d6", 336: "#104281"}; mk = {24: "o", 168: "s", 336: "^"}
mm = met[met.detector.str.startswith("ewma")].assign(w=lambda v: v.detector.str[5:].astype(float)).groupby(["w", "hours"]).false_alarm.mean().unstack(); ww = W.false_alarm.groupby(["weight", "hours"]).mean().unstack()
for a, M, t in zip(A, (mm, ww), ("a  Compressor", "b  36 wind turbines")):
    for H in ramp: a.plot(range(6), 100 * M.loc[ws, H], color=ramp[H], marker=mk[H], ms=5, lw=1.8, label=f"{H//24} day{'s' if H > 24 else ''} of normal data")
    a.set_xticks(range(6), ["1\n(none)", "0.5", "0.2", "0.1", "0.05", "0.02\n(longest)"]); a.set_xlabel("EWMA weight (memory)"); a.set_title(t); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True); a.set_ylim(0, 95)
A[0].set_ylabel("Mean false alarms (%)"); f.legend(*A[0].get_legend_handles_labels(), loc="outside lower center", ncol=3); save(f, "fig5_memory")

# 6 spread over turbines
f, a = plt.subplots(figsize=(6.6, 2.8)); g = np.random.default_rng(0); S = W.ok.xs(1.0, level="weight").unstack("hours")
for i, H in enumerate(Hs):
    for j, (F, col, m) in enumerate(zip("ABC", C, "os^")): v = 100 * S.loc[F, H].to_numpy(); a.scatter(i + (j - 1) * .25 + g.uniform(-.07, .07, len(v)), v, color=col, marker=m, s=17, alpha=.8, lw=0, label=f"Wind farm {F}" if i == 0 else None)
a.axhline(90, color=INK, lw=1, ls="--"); a.text(-.45, 92, "90% needed", fontsize=8); a.set_xticks(range(6), ["1", "4", "7", "14", "28", "56"]); a.set_xlabel("Days of normal data"); a.set_ylabel("Reliable limits per turbine (%)"); a.set_ylim(-3, 106); a.set_xlim(-.5, 5.5); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True); a.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3); save(f, "fig6_turbines")

# 7 fresh turbines: length of the record, and the hold-out check
import os
q = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fresh_results.csv")); f, A = plt.subplots(1, 2, figsize=(6.6, 3.0), layout="constrained", sharey=True); x = q.days
A[0].fill_between(x, q.lo, q.hi, color=C[0], alpha=.18, lw=0); A[0].plot(x, q.rel, color=C[0], marker="o", ms=5, lw=1.8, label="Residual detector, 95% interval"); A[0].plot(x, q.rel2, color=INK, marker="D", ms=3.5, lw=1.2, ls="--", label="20 best signals, kept means")
A[1].plot(x, q.pas, color=C[2], marker="s", ms=5, lw=1.8, label="Limit passed the check"); A[1].plot(x, q.fail, color=C[1], marker="^", ms=5, lw=1.8, label="Limit failed the check")
for a, t in zip(A, ("a  Length of the record", "b  Does a passed check help?")): a.axhline(90, color=SOFT, lw=1, ls=":"); a.set_xscale("log"); a.set_xticks([1, 7, 14, 28, 56, 112, 365], ["1", "7", "14", "28", "56", "112", "365"]); a.minorticks_off(); a.set_xlabel("Days of normal data"); a.set_title(t); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True); a.set_ylim(0, 100); a.legend(loc="lower right", fontsize=7.5)
A[0].text(1, 92, "90%", color=SOFT, fontsize=8); A[0].set_ylabel("Reliable limits (%)"); save(f, "fig7_fresh")
