import glob, json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = []
for f in glob.glob("results_ext/*.json"):
    r = json.load(open(f)); rows.append(dict(ds=r["dataset"], H=r["horizon"], model=r["model"], loss=r["loss"], seed=r["seed"], mse=r["test_mse"], mae=r["test_mae"], ep=r["epochs_run"]))
d = pd.DataFrame(rows)
NAME = {"mse": "MSE", "fredf": "FreDF-style", "wst": "WST v1", "wst_spec": "Spectral-WST", "ar_t2": "ARST p=2"}
L = ["mse", "fredf", "wst", "wst_spec", "ar_t2"]
g = d.groupby(["ds", "H", "model", "loss"]).mse.agg(["mean", "std", "count"]).reset_index()
with open("results_ext.md", "w") as f:
    f.write("### Extended validation: test MSE (mean ± sd over 3 seeds), clean training, early stopping (patience 3)\n\n| dataset · horizon · backbone | " + " | ".join(NAME[l] for l in L) + " |\n|" + "---|" * (len(L) + 1) + "\n")
    cells = g[["ds", "H", "model"]].drop_duplicates().sort_values(["ds", "H", "model"]).values.tolist()
    for ds, H, m in cells:
        v = {l: g[(g.ds == ds) & (g.H == H) & (g.model == m) & (g.loss == l)] for l in L}
        if any(len(x) == 0 for x in v.values()): continue
        means = {l: float(v[l]["mean"].iloc[0]) for l in L}; b = min(means.values())
        f.write(f"| {ds} · H{H} · {'DLinear' if m=='dlinear' else 'MLP'} | " + " | ".join((f"**{means[l]:.4f}**" if means[l] == b else f"{means[l]:.4f}") + f" ± {float(v[l]['std'].iloc[0]):.4f}" for l in L) + " |\n")
    f.write("\n### Paired comparisons (per-seed % change of method relative to reference; negative = better)\n\n")
    out = []
    key = ["ds", "H", "model", "seed"]
    for a in ["ar_t2", "wst_spec", "wst"]:
        for b in ["mse", "fredf", "wst"]:
            if a == b: continue
            x = d[d.loss == a].set_index(key).mse; y = d[d.loss == b].set_index(key).mse
            j = pd.concat([x, y], axis=1, keys=["a", "b"]).dropna()
            pct = 100 * (j.a - j.b) / j.b; cm = pct.groupby(level=[0, 1, 2]).mean()
            out.append(dict(method=NAME[a], vs=NAME[b], mean_pct=round(pct.mean(), 3), cells_better=f"{int((cm<0).sum())}/{len(cm)}", seeds_better=f"{int((j.a<j.b).sum())}/{len(j)}",
                            wilcoxon_p=round(stats.wilcoxon(j.a, j.b).pvalue, 4), best_cell=round(cm.min(), 2), worst_cell=round(cm.max(), 2)))
    o = pd.DataFrame(out); o.to_csv("results_ext_paired.csv", index=False); f.write(o.to_markdown(index=False) + "\n")
    # per-horizon mean % vs MSE
    f.write("\n### Mean % change vs MSE by horizon / dataset\n\n")
    rr = []
    for (ds, H), gg in d.groupby(["ds", "H"]):
        row = {"dataset": ds, "H": H}
        for a in ["fredf", "wst", "wst_spec", "ar_t2"]:
            x = gg[gg.loss == a].set_index(["model", "seed"]).mse; y = gg[gg.loss == "mse"].set_index(["model", "seed"]).mse
            j = pd.concat([x, y], axis=1, keys=["a", "b"]).dropna(); row[NAME[a]] = round((100 * (j.a - j.b) / j.b).mean(), 2) if len(j) else np.nan
        rr.append(row)
    f.write(pd.DataFrame(rr).to_markdown(index=False) + "\n")
print(open("results_ext.md").read())
g.to_csv("results_ext.csv", index=False)
