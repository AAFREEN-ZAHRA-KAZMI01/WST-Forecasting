import json, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = [json.load(open(f)) | {"f": f} for f in glob.glob("results_cmp/*.json")]
df = pd.DataFrame([{"dataset": r["dataset"], "setting": r["setting"], "model": r["dataset_model_loss"][0], "loss": r["dataset_model_loss"][1],
                    "seed": r["seed"], "mse": r["test_mse"], "mae": r["test_mae"], "ep": r["epochs_run"]} for r in rows])
NAME = {"mse": "MSE", "fredf_off": "FreDF (official loss)", "timeo1_off": "Time-o1 (official loss)", "distdf_off": "DistDF (official loss)",
        "wst": "WST (ours)", "wst_spec": "WST-S (ours)", "ar_t2": "WST-AR(2) (ours)"}
ORDER = list(NAME)
g = df.groupby(["dataset", "setting", "model", "loss"]).agg(mse=("mse", "mean"), mse_sd=("mse", "std"), mae=("mae", "mean"), mae_sd=("mae", "std"), n=("seed", "count"), ep=("ep", "mean")).reset_index()
g.to_csv("results_cmp_summary.csv", index=False)
# paired
piv = df.pivot_table(index=["dataset", "setting", "model", "seed"], columns="loss", values="mse")
pm = df.pivot_table(index=["dataset", "setting", "model", "seed"], columns="loss", values="mae")
out = []
for a in ["wst", "wst_spec", "ar_t2"]:
    for b in ["mse", "fredf_off", "timeo1_off", "distdf_off"]:
        d = ((piv[a] / piv[b] - 1) * 100).dropna(); dm = ((pm[a] / pm[b] - 1) * 100).dropna()
        cell = d.groupby(level=[0, 1, 2]).mean()
        try: p = wilcoxon(d.values).pvalue
        except Exception: p = np.nan
        out.append({"ours": NAME[a], "vs": NAME[b], "mean_mse_delta_pct": d.mean(), "mean_mae_delta_pct": dm.mean(), "cells_better": int((cell < 0).sum()), "cells": len(cell),
                    "seeds_better": int((d < 0).sum()), "pairs": len(d), "wilcoxon_p": p, "best_cell_pct": cell.min(), "worst_cell_pct": cell.max()})
pr = pd.DataFrame(out); pr.to_csv("results_cmp_paired.csv", index=False)
print(pr.round(3).to_string())
# figure: % change vs MSE per setting
cells = [(d, s, m) for s in ["clean", "contam"] for d in ["ETTh1", "ETTh2"] for m in ["dlinear", "mlp"]]
lab = [f"{d}\n{'DLinear' if m=='dlinear' else 'MLP'}\n{'clean' if s=='clean' else 'contam.'}" for d, s, m in cells]
cols = {"fredf_off": "#9aa5b1", "timeo1_off": "#6b7b8c", "distdf_off": "#3e4c59", "wst": "#e8590c", "wst_spec": "#1c7ed6", "ar_t2": "#2f9e44"}
fig, ax = plt.subplots(figsize=(13, 5.2)); w = 0.13
for i, l in enumerate(cols):
    v = []
    for c in cells:
        a = g[(g.dataset == c[0]) & (g.setting == c[1]) & (g.model == c[2])].set_index("loss").mse
        v.append((a[l] / a["mse"] - 1) * 100)
    ax.bar(np.arange(len(cells)) + (i - 2.5) * w, v, w, label=NAME[l], color=cols[l])
ax.axhline(0, color="k", lw=.8); ax.set_xticks(range(len(cells))); ax.set_xticklabels(lab, fontsize=8)
ax.set_ylabel("test MSE change vs MSE (%)  (lower = better)"); ax.set_title("Official-loss ports vs our WST family (H=96, mean of 5 seeds)")
ax.legend(ncol=6, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2)); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figs/fig11_official_vs_ours.png", dpi=300)
