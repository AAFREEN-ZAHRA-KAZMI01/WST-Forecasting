"""Compare AR-whitened Student-t variants with baselines (paired by seed 0-2)."""
import glob, json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def es3(val, test):
    best, bi, bad = np.inf, 0, 0
    for e, v in enumerate(val):
        if v < best - 1e-5: best, bi, bad = v, e, 0
        else:
            bad += 1
            if bad >= 3: break
    return test[bi]

rows = []
for f in glob.glob("results_imp/*.json"):
    r = json.load(open(f)); h = r["hist"]
    rows.append(dict(dataset=r["dataset"], setting=r["setting"], model=r["model"], method=r["variant"], seed=r["seed"],
                     es3=es3(h["val_mse"], h["test_mse"]), last=h["test_mse"][-1]))
for f in glob.glob("results/*.json"):
    r = json.load(open(f))
    if r["setting"] in ("clean", "contam") and r["loss"] in ("mse", "fredf", "timeo1", "wst") and r["seed"] < 5:
        rows.append(dict(dataset=r["dataset"], setting=r["setting"], model=r["model"], method="orig_" + r["loss"], seed=r["seed"],
                         es3=r["test_mse"], last=np.nan))
d = pd.DataFrame(rows)
NAME = {"orig_mse": "MSE", "orig_fredf": "FreDF-style", "orig_timeo1": "Time-o1-style", "wst_base": "WST (ours, v1)", "wst_spec": "Spectral-WST (ours, v2)",
        "ar_t": "ARST p=8 (ours, v3)", "ar_g": "AR-Gauss p=8", "ar_t2": "ARST p=2", "ar_t4": "ARST p=4", "ar_t16": "ARST p=16", "ar_t_sched": "ARST p=8 + 30ep cosine"}
M = [m for m in NAME if m in set(d.method)]
cells = d.groupby(["dataset", "setting", "model"]).size().index.tolist()
CL = lambda c: f"{c[1]} · {c[0]} {'DLinear' if c[2]=='dlinear' else 'MLP'}"
out = {}
for key in ["es3", "last"]:
    tab = d[d.seed < 3].groupby(["dataset", "setting", "model", "method"])[key].mean().unstack("method")
    tab = tab[[m for m in M if m in tab.columns]]
    out[key] = tab
    tab.rename(columns=NAME).round(4).to_csv(f"results_ar_{key}.csv")

def paired(a, b, key="es3"):
    """paired seed-level differences (a - b) in % of b, over all cells x seeds"""
    x = d[d.method == a].set_index(["dataset", "setting", "model", "seed"])[key]
    y = d[d.method == b].set_index(["dataset", "setting", "model", "seed"])[key]
    j = pd.concat([x, y], axis=1, keys=["a", "b"]).dropna()
    pct = 100 * (j.a - j.b) / j.b
    cellmean = pct.groupby(level=[0, 1, 2]).mean()
    w = stats.wilcoxon(j.a, j.b).pvalue if len(j) > 5 else np.nan
    return dict(n_pairs=len(j), mean_pct=pct.mean(), cells_better=int((cellmean < 0).sum()), n_cells=len(cellmean), seeds_better=int((j.a < j.b).sum()), wilcoxon_p=w, worst_cell=cellmean.max(), best_cell=cellmean.min())

comp = []
for key in ["es3", "last"]:
    for a in [m for m in ["ar_t", "ar_g", "ar_t2", "ar_t4", "ar_t16", "ar_t_sched", "wst_spec"] if m in set(d.method)]:
        for b in ["orig_mse", "orig_fredf", "wst_base", "wst_spec"]:
            if a == b or (key == "last" and b.startswith("orig_")) or b not in set(d.method): continue
            r = paired(a, b, key); r.update(rule="early stopping" if key == "es3" else "last epoch", method=NAME[a], vs=NAME[b]); comp.append(r)
comp = pd.DataFrame(comp)[["rule", "method", "vs", "mean_pct", "cells_better", "n_cells", "seeds_better", "n_pairs", "wilcoxon_p", "best_cell", "worst_cell"]]
comp.round(4).to_csv("results_ar_paired.csv", index=False)

with open("results_ar.md", "w") as f:
    for key, lab in [("es3", "early stopping (patience 3)"), ("last", "last epoch")]:
        t = out[key].copy(); t.index = [CL((i[0], i[1], i[2])) for i in t.index]
        t = t.rename(columns=NAME)
        f.write(f"### Mean test MSE, 3 seeds — {lab}\n\n")
        f.write("| setting | " + " | ".join(t.columns) + " |\n|" + "---|" * (len(t.columns) + 1) + "\n")
        for idx, row in t.iterrows():
            vals = row.values.astype(float); best = np.nanmin(vals)
            f.write(f"| {idx} | " + " | ".join("–" if np.isnan(v) else (f"**{v:.4f}**" if v == best else f"{v:.4f}") for v in vals) + " |\n")
        f.write("\n")
    f.write("### Paired comparisons (per-seed % change of the first method relative to the second; negative = first is better)\n\n")
    f.write(comp.round(3).to_markdown(index=False) + "\n")
KEY = ["orig_mse", "orig_fredf", "wst_base", "wst_spec", "ar_t2", "ar_t"]
d5 = d[d.method.isin(KEY)]
t5 = d5.groupby(["dataset", "setting", "model", "method"])["es3"].agg(["mean", "count"])
cnt = t5["count"].unstack("method").min().min()
tab5 = t5["mean"].unstack("method")[[m for m in KEY if m in set(d5.method)]]
with open("results_ar.md", "a") as f:
    f.write(f"\n### Key methods with 5 seeds (n = {int(cnt)} seeds per cell), early stopping\n\n| setting | " + " | ".join(NAME[c] for c in tab5.columns) + " |\n|" + "---|" * (len(tab5.columns) + 1) + "\n")
    for idx, row in tab5.iterrows():
        v = row.values.astype(float); b = np.nanmin(v)
        f.write(f"| {CL(idx)} | " + " | ".join(f"**{x:.4f}**" if x == b else f"{x:.4f}" for x in v) + " |\n")
    f.write("\n#### Paired comparisons on 5 seeds (40 seed-pairs)\n\n")
    rr = []
    for a in ["ar_t2", "ar_t", "wst_spec", "wst_base"]:
        for b in ["orig_mse", "orig_fredf", "wst_base", "wst_spec"]:
            if a == b: continue
            r = paired(a, b, "es3"); r.update(method=NAME[a], vs=NAME[b]); rr.append(r)
    f.write(pd.DataFrame(rr)[["method", "vs", "mean_pct", "cells_better", "n_cells", "seeds_better", "n_pairs", "wilcoxon_p", "best_cell", "worst_cell"]].round(3).to_markdown(index=False) + "\n")
print(open("results_ar.md").read())

# figure: % change vs WST v1 and vs MSE, per cell
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.color": "#e4e3df", "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]; MK = ["o", "s", "^", "D", "v"]
for a_, (ref, ttl) in zip(ax, [("orig_mse", "vs MSE"), ("wst_base", "vs WST v1")]):
    for k, m in enumerate([m for m in ["wst_spec", "ar_t2", "ar_t"] if m in set(d.method)]):
        t = out["es3"]; pc = (100 * (t[m] - t[ref]) / t[ref]).values
        a_.scatter(np.full(len(pc), k) + np.linspace(-.12, .12, len(pc)), pc, s=14, color=COL[k], alpha=.45, lw=0)
        a_.plot(k, pc.mean(), marker=MK[k], ms=9, color=COL[k], mec="#fcfcfb")
    a_.axhline(0, color="#52514e", lw=1); a_.set_title(f"test MSE change {ttl} (early stopping)")
    a_.set_xticks(range(3)); a_.set_xticklabels(["Spectral-WST", "ARST p=2", "ARST p=8"])
ax[0].set_ylabel("% change (negative = better)")
fig.tight_layout(); fig.savefig("figs/fig9_ar_vs_baselines.png", dpi=170)
