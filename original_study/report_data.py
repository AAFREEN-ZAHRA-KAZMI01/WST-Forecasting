"""Collect every number used in the Word report from the raw run logs (no manual transcription)."""
import glob, json
import numpy as np
import pandas as pd
from PIL import Image

L = ["mse", "fredf", "timeo1", "distdf", "wgauss", "wst"]
NAMES = {"mse": "MSE (DF)", "fredf": "FreDF-style", "timeo1": "Time-o1-style", "distdf": "DistDF-style",
         "wgauss": "WG-Loss (ours)", "wst": "WST-Loss (ours)"}
rows = [json.load(open(f)) for f in glob.glob("results/*.json")]
df = pd.DataFrame([{k: r[k] for k in ["dataset", "setting", "model", "loss", "seed", "test_mse", "test_mae",
                                       "best_val_mse", "epochs_run", "best_epoch"]} for r in rows])
cols = [("ETTh1", "dlinear"), ("ETTh1", "mlp"), ("ETTh2", "dlinear"), ("ETTh2", "mlp")]
MN = {"dlinear": "DLinear", "mlp": "MLP"}
out = {"cols": [f"{d} {MN[m]}" for d, m in cols], "names": NAMES}

def grid(setting, losses=L, n_expected=None):
    tab = []
    stats = {}
    for lo in losses:
        row = []
        for d, m in cols:
            v = df[(df.setting == setting) & (df.dataset == d) & (df.model == m) & (df.loss == lo)].test_mse.values
            row.append((float(v.mean()), float(v.std(ddof=1)), len(v)) if len(v) else None)
        stats[lo] = row
    best = [min((stats[lo][j][0], lo) for lo in losses if stats[lo][j])[1] for j in range(len(cols))]
    for lo in losses:
        tab.append({"loss": NAMES.get(lo, lo), "cells": [f"{c[0]:.4f} ± {c[1]:.4f}" if c else "–" for c in stats[lo]],
                    "bold": [best[j] == lo for j in range(len(cols))]})
    return tab, stats, best

out["clean"], sc, best_clean = grid("clean")
out["contam"], sk, best_contam = grid("contam")
out["n_best_wst"] = int(sum(b == "wst" for b in best_clean + best_contam))
out["best_clean"], out["best_contam"] = best_clean, best_contam

# percentage changes vs MSE and margins vs FreDF-style
pct, marg_pct, marg_sd = [], [], []
for st, S in (("clean", sc), ("contam", sk)):
    for j in range(len(cols)):
        mse, fre, wst = S["mse"][j][0], S["fredf"][j][0], S["wst"][j][0]
        pct.append(100 * (wst - mse) / mse)
        marg_pct.append(100 * (fre - wst) / fre)
        marg_sd.append((fre - wst) / S["fredf"][j][1])
out["wst_vs_mse_pct"] = {"min": min(pct), "max": max(pct), "all": pct}
out["wst_vs_fredf_pct"] = {"min": min(marg_pct), "max": max(marg_pct)}
out["wst_vs_fredf_sd"] = marg_sd
out["n_margin_below_1sd"] = int(sum(m < 1 for m in marg_sd))
# contamination effect
eff = {}
for lo in ["mse", "wgauss", "wst", "fredf"]:
    eff[lo] = [100 * (sk[lo][j][0] - sc[lo][j][0]) / sc[lo][j][0] for j in range(len(cols))]
out["contam_effect_pct"] = eff
# distdf vs mse
out["distdf_vs_mse_pct"] = [100 * (sc["distdf"][j][0] - sc["mse"][j][0]) / sc["mse"][j][0] for j in range(len(cols))] + \
                           [100 * (sk["distdf"][j][0] - sk["mse"][j][0]) / sk["mse"][j][0] for j in range(len(cols))]
# wgauss vs mse on ETTh2 DLinear clean + seeds better
g = df[(df.setting == "clean") & (df.dataset == "ETTh2") & (df.model == "dlinear")]
b = g[g.loss == "mse"].set_index("seed").test_mse; w = g[g.loss == "wgauss"].set_index("seed").test_mse
out["wg_etth2_dl"] = {"pct": 100 * (w.mean() - b.mean()) / b.mean(), "better": int((w.sort_index() < b.sort_index()).sum())}

# validation / epochs diagnostics (ETTh1 DLinear clean)
v = (df[(df.setting == "clean") & (df.dataset == "ETTh1") & (df.model == "dlinear")]
     .groupby("loss").agg(val=("best_val_mse", "mean"), test=("test_mse", "mean"), ep=("epochs_run", "mean"),
                          best_ep=("best_epoch", "mean")))
out["val_table"] = [{"loss": NAMES[lo], "val": f"{v.loc[lo, 'val']:.4f}", "test": f"{v.loc[lo, 'test']:.4f}",
                     "ep": f"{v.loc[lo, 'ep']:.1f}", "best_ep": f"{v.loc[lo, 'best_ep'] + 1:.1f}"} for lo in L]
ep_all = df[df.setting == "clean"].groupby("loss")[["epochs_run", "best_epoch"]].mean()
out["epochs_mse"] = float(ep_all.loc["mse", "epochs_run"]); out["epochs_wst"] = float(ep_all.loc["wst", "epochs_run"])

# ablation
AB = {"mse": "MSE", "wst_iso": "Student-t, isotropic Σ = σ²I", "wst_diag": "Student-t, diagonal Σ", "wst": "Student-t, full Σ (WST-Loss)"}
abl = []
for lo in AB:
    cells = []
    for d, m in cols:
        x = df[(df.setting == "clean") & (df.dataset == d) & (df.model == m) & (df.loss == lo)].test_mse.values
        cells.append(f"{x.mean():.4f} ± {x.std(ddof=1):.4f}")
    abl.append({"loss": AB[lo], "cells": cells})
out["ablation"] = abl

# ablation under fixed budget (3 seeds, final-epoch model)
ablf = []
for lo in AB:
    cells = []
    for d, m in cols:
        x = df[(df.setting == "fixed") & (df.dataset == d) & (df.model == m) & (df.loss == lo)].test_mse.values
        cells.append(f"{x.mean():.4f} ± {x.std(ddof=1):.4f}" if len(x) > 1 else "–")
    ablf.append({"loss": AB[lo], "cells": cells})
out["ablation_fixed"] = ablf

# linear reference
ref = json.load(open("results_linear_reference.json"))
lr = []
for d in ["ETTh1", "ETTh2"]:
    for tag in ["clean", "contam"]:
        r = ref[f"{d}_{tag}"]
        lr.append({"dataset": d, "setting": tag,
                   "ols": float(np.mean([x["ols_test_mse"] for x in r])),
                   "ridge": float(np.mean([x["ridge_test_mse"] for x in r]))})
out["linear_ref"] = lr

# residual-correlation diagnostics
rc = pd.read_csv("results_residual_correlation.csv")
out["resid"] = {f"{r.dataset}|{r.loss}": [float(r.mean_abs_offdiag_corr_residual),
                                           None if pd.isna(r.mean_abs_offdiag_corr_whitened) else float(r.mean_abs_offdiag_corr_whitened)]
                for r in rc.itertuples()}

# nu
nus = {}
for r in rows:
    if r["loss"] == "wst" and r["setting"] in ("clean", "contam"):
        nus.setdefault((r["dataset"], r["model"], r["setting"]), []).append(r["hist"]["nu"][-1])
out["nu_final"] = {f"{k[0]}|{k[1]}|{k[2]}": float(np.mean(x)) for k, x in nus.items()}

# fixed-budget control
fx = df[df.setting == "fixed"]
if len(fx):
    tab, S, best = grid("fixed")
    for t in tab:
        t["cells"] = [c.replace("–", "–") for c in t["cells"]]
    out["fixed"] = tab; out["fixed_best"] = best
    out["fixed_stats"] = {lo: [None if c is None else list(c) for c in S[lo]] for lo in L}
    # same seeds' early-stopped numbers for the same loss, for reference
    ref_rows = []
    for lo in L:
        row = []
        for d, m in cols:
            x = df[(df.setting == "clean") & (df.dataset == d) & (df.model == m) & (df.loss == lo) & (df.seed < 3)].test_mse.values
            row.append(float(x.mean()))
        ref_rows.append(row)
    out["fixed_vs_es"] = ref_rows

out["figs"] = {}
for f in ["fig1_validation_curves", "fig2_training_objectives", "fig3_test_mse_clean", "fig4_test_mse_contaminated",
          "fig5_learned_nu", "fig6_residual_correlation"]:
    im = Image.open(f"figs/{f}.png"); out["figs"][f] = list(im.size)
json.dump(out, open("report_data.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ["n_best_wst", "wst_vs_mse_pct", "wst_vs_fredf_pct", "wst_vs_fredf_sd", "n_margin_below_1sd",
                                      "contam_effect_pct", "distdf_vs_mse_pct", "wg_etth2_dl", "epochs_mse", "epochs_wst"]}, indent=1, default=float))
print(json.dumps(out.get("fixed_vs_es"), default=float)); print(out.get("fixed_best"))
for t in out.get("fixed", []):
    print(t["loss"], t["cells"])
