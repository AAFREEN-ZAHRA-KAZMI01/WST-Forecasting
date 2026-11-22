"""Analysis of the ablation grid (results_abl/) -> results_abl_*.csv + figs/fig12..fig14"""
import json, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = [json.load(open(f)) for f in glob.glob("results_abl/*.json")]
df = pd.DataFrame([{"dataset": r["dataset"], "setting": r["setting"], "model": r["dataset_model_loss"][0], "loss": r["dataset_model_loss"][1], "seed": r["seed"],
                    "mse": r["test_mse"], "mae": r["test_mae"], "ep": r["epochs_run"], "nu": (r["hist"]["nu"][-1] if r["hist"]["nu"] and r["hist"]["nu"][-1] is not None else np.nan)} for r in R])
CELLS = [(d, m) for d in ["ETTh1", "ETTh2"] for m in ["dlinear", "mlp"]]
CN = {c: f"{c[0]} {'DLinear' if c[1]=='dlinear' else 'MLP'}" for c in CELLS}
def piv(setting, val="mse"):
    return df[df.setting == setting].pivot_table(index=["dataset", "model", "seed"], columns="loss", values=val)
def paired(P, a, b):
    q = P[[a, b]].dropna(); d = (q[a] / q[b] - 1) * 100
    try: p = wilcoxon(d.values).pvalue if len(d) > 5 else np.nan
    except ValueError: p = np.nan
    cell = d.groupby(level=[0, 1]).mean()
    return {"delta_pct": d.mean(), "wins": int((d < 0).sum()), "pairs": len(d), "cells_better": int((cell < 0).sum()), "cells": len(cell), "p": p}
def cellmeans(setting, losses):
    g = df[df.setting == setting].groupby(["dataset", "model", "loss"]).agg(mse=("mse", "mean"), sd=("mse", "std"), mae=("mae", "mean"), n=("seed", "count"), ep=("ep", "mean"), nu=("nu", "mean")).reset_index()
    return g[g.loss.isin(losses)]
out = {}
P = piv("clean")
# ---- A: likelihood x covariance (5 seeds)
COVS = ["iso", "diag", "full", "spec", "ar2"]
NAME = {("gauss", "iso"): "abl_g_iso", ("gauss", "diag"): "abl_g_diag", ("gauss", "full"): "wgauss", ("gauss", "spec"): "abl_g_spec", ("gauss", "ar2"): "abl_g_ar2",
        ("t", "iso"): "wst_iso", ("t", "diag"): "wst_diag", ("t", "full"): "wst", ("t", "spec"): "wst_spec", ("t", "ar2"): "ar_t2"}
PARAMS = {"iso": 1, "diag": 96, "full": 4656, "spec": 49, "ar2": 3}
rowsA, rowsT = [], []
for lik in ["gauss", "t"]:
    for c in COVS:
        n = NAME[(lik, c)]; r = {"likelihood": "Gaussian" if lik == "gauss" else "Student-t", "covariance": c, "loss": n, "params/channel": PARAMS[c] + (1 if lik == "t" else 0)}
        for cell in CELLS:
            q = P.loc[cell][n] if n in P else pd.Series(dtype=float); r[CN[cell]] = q.mean()
        r["mean Δ vs MSE %"] = paired(P, n, "mse")["delta_pct"] if n in P else np.nan
        rowsA.append(r)
for c in COVS:   # effect of replacing Gaussian by Student-t at fixed covariance
    if NAME[("t", c)] in P and NAME[("gauss", c)] in P:
        rowsT.append({"covariance": c, **paired(P, NAME[("t", c)], NAME[("gauss", c)])})
for c in ["iso", "diag", "spec", "ar2"]:  # covariance effect inside Student-t, relative to full
    if NAME[("t", c)] in P: rowsT.append({"covariance": f"t: {c} vs full", **paired(P, NAME[("t", c)], "wst")})
A = pd.DataFrame(rowsA); T = pd.DataFrame(rowsT); A.to_csv("results_abl_A.csv", index=False); T.to_csv("results_abl_factors.csv", index=False)
# ---- B/C/D (3 seeds), paired with the full model on seeds 0-2
P3 = P[P.index.get_level_values("seed") < 3]     # blocks B-D use seeds 0-2: compare everything on the same seeds
def block(losses, ref):
    P = P3; rows = []
    for l in losses:
        if l not in P: continue
        r = {"loss": l}
        for cell in CELLS: r[CN[cell]] = P.loc[cell][l].dropna().mean()
        if l != ref: r.update({f"vs {ref} " + k: v for k, v in paired(P, l, ref).items() if k in ("delta_pct", "wins", "pairs", "p")})
        r["vs MSE %"] = paired(P, l, "mse")["delta_pct"]
        rows.append(r)
    return pd.DataFrame(rows)
B = block(["wst", "abl_t_full_nu3", "abl_t_full_nu10", "abl_t_full_nu30", "wgauss"], "wst"); B.to_csv("results_abl_nu.csv", index=False)
rowsC = []
for cov, a, b_ in [("full", "wst", "abl_t_full_nold"), ("spectral", "wst_spec", "abl_t_spec_nold"), ("AR(2)", "ar_t2", "abl_t_ar2_nold")]:
    if b_ not in P3: continue
    pr = paired(P3, b_, a); r = {"covariance": cov, "loss (with)": a, "loss (without)": b_}
    for cell in CELLS: r[CN[cell] + " with / without"] = f"{P3.loc[cell][a].mean():.4f} / {P3.loc[cell][b_].mean():.4f}"
    r.update({"vs MSE % (with)": paired(P3, a, "mse")["delta_pct"], "vs MSE % (without)": paired(P3, b_, "mse")["delta_pct"], "without vs with %": pr["delta_pct"], "pairs worse without": pr["pairs"] - pr["wins"], "pairs": pr["pairs"], "p": pr["p"]})
    rowsC.append(r)
C = pd.DataFrame(rowsC); C.to_csv("results_abl_logdet.csv", index=False)
D = block(["abl_t_ar1", "ar_t2", "ar_t4", "ar_t", "ar_t16", "wst"], "ar_t2"); D.to_csv("results_abl_arorder.csv", index=False)
# learned nu at the end of training
NU = df[(df.setting == "clean") & df.nu.notna()].groupby("loss").nu.agg(["mean", "min", "max"]).round(2); NU.to_csv("results_abl_nu_learned.csv")
# ---- E: contamination (paired clean vs contam, same seed)
Pc = piv("contam"); rowsE = []
for l in ["mse", "wgauss", "wst_iso", "wst", "abl_g_spec", "wst_spec", "abl_g_ar2", "ar_t2"]:
    if l not in Pc: continue
    q = pd.concat([P[l].rename("clean"), Pc[l].rename("contam")], axis=1).dropna()
    r = {"loss": l, "clean": q.clean.mean(), "contaminated": q.contam.mean(), "degradation %": ((q.contam / q.clean - 1) * 100).mean(), "pairs": len(q)}
    if "mse" in Pc and l != "mse": r["contam vs MSE %"] = paired(Pc, l, "mse")["delta_pct"]
    rowsE.append(r)
E = pd.DataFrame(rowsE); E.to_csv("results_abl_contam.csv", index=False)
# ---- F: fixed budget (last epoch) vs early stopping, seeds 0-2
Pf = piv("fixed"); rowsF = []
for l in ["mse", "wgauss", "wst", "wst_spec", "ar_t2"]:
    if l not in Pf: continue
    q = pd.concat([P[l].rename("es"), Pf[l].rename("fixed")], axis=1).dropna()
    div = int((q.fixed > 1.0).sum())
    r = {"loss": l, "early stopping (mean)": q.es.mean(), "fixed 15 ep. (mean)": q.fixed.mean(), "fixed 15 ep. (median)": q.fixed.median(), "diverged runs": div, "pairs": len(q),
         "fixed vs early stopping %": ((q.fixed / q.es - 1) * 100).median() if div else ((q.fixed / q.es - 1) * 100).mean()}
    if "mse" in Pf and l != "mse": r["fixed: vs MSE (fixed) %"] = np.nan if div else paired(Pf, l, "mse")["delta_pct"]
    rowsF.append(r)
F = pd.DataFrame(rowsF); F.to_csv("results_abl_fixed.csv", index=False)
for k, v in [("A", A), ("factors", T), ("nu", B), ("logdet", C), ("AR order", D), ("contam", E), ("fixed", F)]:
    print(f"\n== {k}\n", v.round(4).to_string(index=False))
print("\nlearned nu\n", NU)
# ---- figures
fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1.1, 1]})
M = np.array([[A[(A.likelihood == lk) & (A.covariance == c)]["mean Δ vs MSE %"].values[0] for c in COVS] for lk in ["Gaussian", "Student-t"]])
im = ax[0].imshow(M, cmap="RdBu_r", vmin=-8, vmax=8, aspect="auto")
ax[0].set_xticks(range(5)); ax[0].set_xticklabels([f"{c}\n({PARAMS[c]} par.)" for c in COVS]); ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(["Gaussian", "Student-t"])
for i in range(2):
    for j in range(5): ax[0].text(j, i, f"{M[i, j]:+.1f}%", ha="center", va="center", fontsize=10, color="k")
ax[0].set_title("A. Likelihood × covariance: test MSE vs MSE loss\n(mean over 4 settings × 5 seeds; blue = better)", fontsize=10)
plt.colorbar(im, ax=ax[0], fraction=0.03)
ps = [1, 2, 4, 8, 16]; nm = ["abl_t_ar1", "ar_t2", "ar_t4", "ar_t", "ar_t16"]
for cell, col in zip(CELLS, ["#1c7ed6", "#74c0fc", "#e8590c", "#ffa94d"]):
    v = [P.loc[cell][n].dropna().iloc[:3].mean() / P.loc[cell]["mse"].dropna().iloc[:3].mean() * 100 - 100 if n in P else np.nan for n in nm]
    ax[1].plot(ps, v, "o-", color=col, label=CN[cell])
    if "wst" in P: ax[1].axhline(P.loc[cell]["wst"].iloc[:3].mean() / P.loc[cell]["mse"].iloc[:3].mean() * 100 - 100, color=col, ls=":", lw=1)
ax[1].set_xscale("log", base=2); ax[1].set_xticks(ps); ax[1].set_xticklabels(ps); ax[1].set_xlabel("AR order p (parameters per channel = p+1)")
ax[1].set_ylabel("test MSE vs MSE loss (%)"); ax[1].set_title("D. AR order (dotted: full covariance, 4,656 par.)", fontsize=10); ax[1].legend(fontsize=8, frameon=False)
for a in ax[1:]: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figs/fig12_ablation_lik_cov_ar.png", dpi=300); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
lab = {"wst": "learned ν", "abl_t_full_nu3": "ν = 3", "abl_t_full_nu10": "ν = 10", "abl_t_full_nu30": "ν = 30", "wgauss": "ν = ∞ (Gauss.)"}
b = B.set_index("loss"); ax[0].bar([lab[l] for l in b.index], b["vs MSE %"], color=["#e8590c", "#ffc078", "#ffa94d", "#fd7e14", "#868e96"])
ax[0].tick_params(axis="x", labelsize=8, rotation=20); ax[0].set_title("B. Degrees of freedom (full Σ, seeds 0-2)", fontsize=10); ax[0].set_ylabel("test MSE vs MSE loss (%)")
c2 = C.set_index("covariance"); x = np.arange(len(c2))
ax[1].bar(x - 0.2, c2["vs MSE % (with)"], 0.4, label="with log|Σ|", color="#1c7ed6")
ax[1].bar(x + 0.2, c2["vs MSE % (without)"], 0.4, label="log|Σ| removed", color="#adb5bd")
ax[1].set_xticks(x); ax[1].set_xticklabels(c2.index); ax[1].set_ylabel("test MSE vs MSE loss (%)"); ax[1].legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2); ax[1].set_title("C. Removing the log-determinant term", fontsize=10)
e = E.set_index("loss").drop("mse"); ax[2].bar(range(len(e)), e["contam vs MSE %"], color=["#495057" if l in ("wgauss", "abl_g_spec", "abl_g_ar2") else "#e8590c" for l in e.index])
ax[2].set_xticks(range(len(e))); ax[2].set_xticklabels(e.index, rotation=35, ha="right", fontsize=8); ax[2].set_ylabel("test MSE vs MSE loss (%)")
ax[2].set_title("E. Trained on 10% contaminated labels\n(grey = Gaussian, orange = Student-t)", fontsize=10)
for a in ax: a.axhline(0, color="k", lw=.7); a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figs/fig13_ablation_nu_logdet_contam.png", dpi=300); plt.close()
