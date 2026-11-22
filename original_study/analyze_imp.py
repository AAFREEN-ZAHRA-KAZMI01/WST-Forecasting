"""Analyse improvement runs. Early-stopping (patience 3) and last-epoch results are both derived from the per-epoch logs."""
import glob, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VAR = ["wst_base", "wst_spec", "wst_spec_s", "wst_reg", "wst_sched", "wst_all", "wgauss_reg"]
NAMES = {"wst_base": "WST (original)", "wst_spec": "1: spectral Σ", "wst_spec_s": "1+4: spectral Σ + smooth prior",
         "wst_reg": "4: regularised full Σ", "wst_sched": "3: WST + 30-ep cosine", "wst_all": "1+3+4 combined",
         "wgauss_reg": "4: regularised Gaussian (WG)"}
COLS = [("ETTh1", "dlinear"), ("ETTh1", "mlp"), ("ETTh2", "dlinear"), ("ETTh2", "mlp")]
MN = {"dlinear": "DLinear", "mlp": "MLP"}

def es3(val, test):
    best, bi, bad = np.inf, 0, 0
    for e, v in enumerate(val):
        if v < best - 1e-5:
            best, bi, bad = v, e, 0
        else:
            bad += 1
            if bad >= 3:
                break
    return test[bi], bi + 1

rows = []
for f in glob.glob("results_imp/*.json"):
    r = json.load(open(f)); h = r["hist"]
    t_es, ep_es = es3(h["val_mse"], h["test_mse"])
    rows.append({"dataset": r["dataset"], "setting": r["setting"], "model": r["model"], "variant": r["variant"], "seed": r["seed"],
                 "es3": t_es, "es3_epoch": ep_es, "last": h["test_mse"][-1], "bestval": r["test_mse"],
                 "epochs": len(h["val_mse"]), "nu": h["nu"][-1]})
df = pd.DataFrame(rows)
# original-protocol references (5-seed runs restricted to seeds 0-2 for pairing)
ref = []
for f in glob.glob("results/*.json"):
    r = json.load(open(f))
    if r["setting"] in ("clean", "contam") and r["loss"] in ("mse", "fredf", "wst") and r["seed"] < 3:
        ref.append({"dataset": r["dataset"], "setting": r["setting"], "model": r["model"], "variant": "orig_" + r["loss"],
                    "seed": r["seed"], "es3": r["test_mse"]})
ref = pd.DataFrame(ref)
print("improvement runs:", len(df))

def cell(variant, st, d, m, key):
    src = df if not variant.startswith("orig_") else ref
    v = src[(src.variant == variant) & (src.setting == st) & (src.dataset == d) & (src.model == m)][key]
    return v.mean() if len(v) else np.nan, v.std(ddof=1) if len(v) > 1 else np.nan, len(v)

out = []
for key, lab in [("es3", "early stopping (patience 3)"), ("last", "last epoch (no validation selection)")]:
    for st in ["clean", "contam"]:
        for d, m in COLS:
            base = cell("wst_base", st, d, m, key)[0]
            rowd = {"rule": lab, "setting": st, "col": f"{d} {MN[m]}", "orig_wst_ref": base}
            for v in VAR[1:]:
                mu = cell(v, st, d, m, key)[0]
                rowd[v] = mu; rowd[v + "_pct"] = 100 * (mu - base) / base
            if key == "es3":
                for o in ["orig_mse", "orig_fredf"]:
                    rowd[o] = cell(o, st, d, m, "es3")[0]
            out.append(rowd)
res = pd.DataFrame(out)
res.to_csv("results_improvements.csv", index=False)

summ = []
for lab, g in res.groupby("rule"):
    for v in VAR[1:]:
        pc = g[v + "_pct"].dropna()
        summ.append({"rule": lab, "variant": NAMES[v], "mean_pct_vs_wst": pc.mean(), "settings_better": int((pc < 0).sum()),
                     "n": int(len(pc)), "worst_pct": pc.max(), "best_pct": pc.min()})
summ = pd.DataFrame(summ); summ.to_csv("results_improvements_summary.csv", index=False)

with open("results_improvements.md", "w") as f:
    f.write("## Mean test MSE (3 seeds) of the improved variants\n")
    for lab, g in res.groupby("rule"):
        f.write(f"\n### Rule: {lab}\n\n| setting | col | WST (orig) | " + " | ".join(NAMES[v] for v in VAR[1:]) + " |\n|" + "---|" * (len(VAR) + 2) + "\n")
        for r in g.itertuples():
            vals = [getattr(r, v) for v in VAR[1:]]
            best = np.nanmin(vals + [r.orig_wst_ref])
            fmt = lambda x: (f"**{x:.4f}**" if abs(x - best) < 1e-12 else f"{x:.4f}") if not np.isnan(x) else "–"
            f.write(f"| {r.setting} | {r.col} | {fmt(r.orig_wst_ref)} | " + " | ".join(fmt(x) for x in vals) + " |\n")
    f.write("\n## Average change vs the original WST (negative = better)\n\n" + summ.to_markdown(index=False, floatfmt=".2f") + "\n")
print(open("results_improvements.md").read())

# ---- figures ----
INK2, SURF, GRID = "#52514e", "#fcfcfb", "#e4e3df"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold"})
COL = dict(zip(VAR, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]))
MARK = dict(zip(VAR, ["o", "s", "^", "D", "P", "X", "v"]))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (lab, g) in zip(axes, res.groupby("rule")):
    for k, v in enumerate(VAR[1:-1]):
        pc = g[v + "_pct"].dropna().values
        ax.scatter(np.full(len(pc), k) + np.linspace(-0.1, 0.1, len(pc)), pc, s=12, color=COL[v], alpha=0.4, lw=0)
        ax.plot(k, pc.mean(), marker=MARK[v], color=COL[v], ms=8, mec=SURF, mew=1.2)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(VAR) - 2)); ax.set_xticklabels(["1", "1+4", "4", "3", "1+3+4"], fontsize=8)
    ax.set_title(lab, fontsize=9); ax.set_xlabel("variant (idea numbers)")
axes[0].set_ylabel("test MSE change vs original WST (%)  [negative = better]")
fig.suptitle("Improved variants vs original WST: each small dot is one of the 8 settings, big marker is the mean (WG-reg omitted: it diverged, see table)", fontsize=9, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig("figs/fig7_improvements.png", dpi=170); plt.close(fig)

# training curves (clean) for the main variants
hist = {}
for f in glob.glob("results_imp/*.json"):
    r = json.load(open(f))
    hist.setdefault((r["dataset"], r["setting"], r["model"], r["variant"]), []).append(r["hist"])
fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.2))
for ax, (d, m) in zip(axes.ravel(), COLS):
    for v in ["wst_base", "wst_spec", "wst_reg", "wst_sched", "wst_all"]:
        hs = hist.get((d, "clean", m, v))
        if not hs:
            continue
        T = len(hs[0]["val_mse"]); M = np.array([h["test_mse"] for h in hs]).mean(0)
        ax.plot(np.arange(1, T + 1), M, color=COL[v], marker=MARK[v], ms=3, lw=1.6, label=NAMES[v])
    ax.set_title(f"{d} – {MN[m]} (clean)"); ax.set_xlabel("epoch"); ax.set_ylabel("test MSE (mean of 3 seeds)")
h_, l_ = axes[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("figs/fig8_improvement_curves.png", dpi=170); plt.close(fig)
