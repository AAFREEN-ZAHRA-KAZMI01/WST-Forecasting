import json, glob, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.chdir("/home/claude/phase2"); F = "/home/claude/phase4/paper/figs/"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {"mse": "#343a40", "fredf_off": "#74c0fc", "timeo1_off": "#868e96", "distdf_off": "#adb5bd", "wst": "#e8590c", "wst_spec": "#1c7ed6", "ar_t2": "#2f9e44", "wgauss": "#ced4da"}
NM = {"mse": "MSE", "fredf_off": "FreDF†", "timeo1_off": "Time-o1†", "distdf_off": "DistDF†", "wst": "WST", "wst_spec": "WST-S", "ar_t2": "WST-AR(2)", "wgauss": "WG"}
L7 = ["mse", "fredf_off", "timeo1_off", "distdf_off", "wst", "wst_spec", "ar_t2"]
def save(name): plt.tight_layout(); plt.savefig(F + name + ".png", dpi=300); plt.close(); print("saved", name)
# A. influence / weights (analytic, Theorems 2 and 4)
H = 96; u = np.linspace(0, 60, 600)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(u, u, color=COL["mse"], label="Gaussian / MSE: $\\|z\\|$")
for nu, c in [(3, "#e8590c"), (10, "#f08c00"), (30, "#fcc419")]:
    ax[0].plot(u, (nu + H) * u / (nu + u ** 2), color=c, label=f"Student-$t$, $\\nu$={nu}")
ax[0].set_ylim(0, 40); ax[0].set_xlabel("$\\|z\\|$ (whitened residual norm)"); ax[0].set_ylabel("$\\|\\nabla_z \\rho\\|$"); ax[0].set_title("(a) Gradient norm (Theorem 2): bounded and redescending", fontsize=9); ax[0].legend(fontsize=7.5, frameon=False)
dH = np.linspace(0, 8, 400)
for nu, c in [(3, "#e8590c"), (10, "#f08c00"), (30, "#fcc419")]:
    ax[1].plot(dH, (nu + H) / (nu + dH * H), color=c, label=f"$\\nu$={nu}")
ax[1].axhline(1, color=COL["mse"], label="Gaussian / MSE (weight 1)")
ax[1].set_xlabel("$\\delta/H$ (Mahalanobis distance per step)"); ax[1].set_ylabel("weight $(\\nu+H)/(\\nu+\\delta)$"); ax[1].set_title("(b) Implied per-window weight (Theorem 4b)", fontsize=9); ax[1].legend(fontsize=7.5, frameon=False)
save("fig_influence")
# B. tuned comparison
tf = pd.read_csv("results_e_tune_final.csv"); tt = tf.groupby(["ds", "model", "method"]).test.mean().unstack("method")
fig, ax = plt.subplots(figsize=(10, 3.3)); w = 0.12; cells = list(tt.index)
for i, l in enumerate(L7[1:]):
    ax.bar(np.arange(len(cells)) + (i - 2.5) * w, (tt[l] / tt["mse"] - 1) * 100, w, color=COL[l], label=NM[l] + (" (tuned)" if l in ("fredf_off", "timeo1_off", "distdf_off") else " (tuned lr)"))
ax.axhline(0, color="k", lw=.7); ax.set_xticks(range(len(cells))); ax.set_xticklabels([f"{d}\n{'DLinear' if m=='dlinear' else 'MLP'}" for d, m in cells])
ax.set_ylabel("test MSE vs MSE (%)"); ax.set_title("After fair tuning of every method (3 seeds per setting)", fontsize=9.5); ax.legend(ncol=3, fontsize=7.5, frameon=False, loc="lower left")
save("fig_tuned")
# C. base-paper gains: reported* vs our ports
lab = ["FreDF", "Time-o1", "DistDF", "WST", "WST-AR(2)"]
rep = [-2.3, -2.4, -1.1, np.nan, np.nan]
g = pd.read_csv("results_cmp_summary.csv"); q = g[(g.dataset == "ETTh1") & (g.setting == "clean") & (g.model == "dlinear")].set_index("loss").mse
dl = [(q[l] / q["mse"] - 1) * 100 for l in ["fredf_off", "timeo1_off", "distdf_off", "wst", "ar_t2"]]
pt = pd.read_csv("results_e_patchtst.csv"); pq = pt[pt.ds == "ETTh1"].set_index("loss").mse
pp = [(pq[l] / pq["mse"] - 1) * 100 if l in pq else np.nan for l in ["fredf_off", "timeo1_off", "distdf_off", "wst", "ar_t2"]]
fig, ax = plt.subplots(figsize=(8, 3.3)); x = np.arange(5)
ax.bar(x - 0.27, rep, 0.27, color="#ced4da", hatch="//", edgecolor="#868e96", label="reported in original paper* (iTransformer / Fredformer)")
ax.bar(x, dl, 0.27, color="#74c0fc", label="our run, DLinear (5 seeds)"); ax.bar(x + 0.27, pp, 0.27, color="#1c7ed6", label="our run, PatchTST (2 seeds)")
for xi, v in zip(x - 0.27, rep):
    if not np.isnan(v): ax.text(xi, v - 0.15, f"{v:.1f}", ha="center", va="top", fontsize=7)
for xi, v in zip(x, dl): ax.text(xi, v - 0.15, f"{v:.1f}", ha="center", va="top", fontsize=7)
for xi, v in zip(x + 0.27, pp):
    if not np.isnan(v): ax.text(xi, v - 0.15, f"{v:.1f}", ha="center", va="top", fontsize=7)
ax.axhline(0, color="k", lw=.7); ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel("test MSE change vs DF/MSE (%)"); ax.set_ylim(-4.8, 0.6)
ax.set_title("ETTh1, H = 96: improvement over the MSE-trained backbone", fontsize=9.5); ax.legend(fontsize=7, frameon=False, loc="lower left")
save("fig_basegain")
# D. horizon
ex = pd.read_csv("results_ext.csv"); h7 = pd.read_csv("results_e_h720.csv")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3), sharey=False)
for k, ds in enumerate(["ETTh1", "ETTh2"]):
    base = g[(g.dataset == ds) & (g.setting == "clean") & (g.model == "dlinear")].set_index("loss").mse
    for l in ["wst", "wst_spec", "ar_t2", "fredf_off"]:
        xs, ys = [], []
        if l in base: xs.append(96); ys.append((base[l] / base["mse"] - 1) * 100)
        for Hh in (192, 336):
            e = ex[(ex.ds == ds) & (ex.H == Hh) & (ex.model == "dlinear")].set_index("loss")["mean"]
            if l in e: xs.append(Hh); ys.append((e[l] / e["mse"] - 1) * 100)
        e7 = h7[h7.ds == ds].set_index("loss").mse
        if l in e7: xs.append(720); ys.append((e7[l] / e7["mse"] - 1) * 100)
        ax[k].plot(xs, ys, "o-" if l != "fredf_off" else "s--", color=COL[l], label=NM[l] + (" (H = 96, 720 only)" if l == "fredf_off" else ""))
    ax[k].axhline(0, color="k", lw=.7); ax[k].set_xscale("log"); ax[k].minorticks_off(); ax[k].set_xticks([96, 192, 336, 720]); ax[k].set_xticklabels([96, 192, 336, 720])
    ax[k].set_xlabel("forecast horizon H"); ax[k].set_ylabel("test MSE vs MSE (%)"); ax[k].set_title(f"{ds}, DLinear", fontsize=9.5)
ax[0].legend(fontsize=7.5, frameon=False)
save("fig_horizon")
# E. datasets
ds_ = pd.read_csv("results_e_datasets.csv")
rows = []
for ds in ["ETTh1", "ETTh2"]:
    b = g[(g.dataset == ds) & (g.setting == "clean") & (g.model == "dlinear")].set_index("loss").mse; rows.append((ds, b))
em = ex[(ex.ds == "ETTm1")].set_index("loss")["mean"]; rows.append(("ETTm1", em))
for ds in ["ETTm2", "exchange_rate", "electricity"]:
    rows.append(({"exchange_rate": "Exchange", "electricity": "Electricity‡"}.get(ds, ds), ds_[ds_.ds == ds].set_index("loss").mse))
fig, ax = plt.subplots(figsize=(10, 3.3)); w = 0.15
for i, l in enumerate(["fredf_off", "timeo1_off", "wst", "wst_spec", "ar_t2"]):
    ax.bar(np.arange(len(rows)) + (i - 2) * w, [((b[l] / b["mse"] - 1) * 100 if l in b else np.nan) for _, b in rows], w, color=COL[l], label=NM[l])
ax.axhline(0, color="k", lw=.7); ax.set_xticks(range(len(rows))); ax.set_xticklabels([n for n, _ in rows]); ax.set_ylabel("test MSE vs MSE (%)")
ax.set_title("Six datasets, DLinear, H = 96 (ETTm1: official-loss baselines not run)", fontsize=9.5); ax.legend(ncol=5, fontsize=7.5, frameon=False, loc="upper left")
save("fig_datasets")
# F. PatchTST
fig, ax = plt.subplots(1, 2, figsize=(9, 3.0))
for k, ds in enumerate(["ETTh1", "ETTh2"]):
    q = pt[pt.ds == ds].set_index("loss"); ls = [l for l in L7 if l in q.index]
    ax[k].bar(range(len(ls)), q.loc[ls, "mse"], yerr=q.loc[ls, "sd"].fillna(0), color=[COL[l] for l in ls], capsize=2)
    ax[k].set_xticks(range(len(ls))); ax[k].set_xticklabels([NM[l] for l in ls], rotation=20, fontsize=7.5); ax[k].set_ylim(q.mse.min() * 0.97, q.mse.max() * 1.03)
    ax[k].set_title(f"PatchTST, {ds}, H = 96 (2 seeds)", fontsize=9.5); ax[k].set_ylabel("test MSE")
save("fig_patchtst")
# G. dynamics: validation curves + learned nu
R = [json.load(open(f)) for f in glob.glob("results_cmp/*_clean_dlinear_*.json")]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
for k, ds in enumerate(["ETTh1", "ETTh2"]):
    for l in L7:
        cur = [r["hist"]["val_mse"] for r in R if r["dataset"] == ds and r["dataset_model_loss"][1] == l]
        m = max(len(c) for c in cur); A = np.full((len(cur), m), np.nan)
        for i, c in enumerate(cur): A[i, :len(c)] = c
        ok = (~np.isnan(A)).sum(0) >= 3
        ax[k].plot(np.arange(1, m + 1)[ok], np.nanmean(A, 0)[ok], color=COL[l], label=NM[l], lw=1.8 if l in ("wst", "wst_spec", "ar_t2") else 1.2)
    ax[k].set_xlabel("epoch"); ax[k].set_ylabel("validation MSE (mean over seeds still training)"); ax[k].set_title(f"({'ab'[k]}) Validation curves, {ds} DLinear", fontsize=9.5)
ax[0].legend(fontsize=7, frameon=False)
for l, ls_ in [("wst", "-"), ("wst_spec", "--"), ("ar_t2", ":")]:
    for ds, c in [("ETTh1", "#1c7ed6"), ("ETTh2", "#e8590c")]:
        cur = [r["hist"]["nu"] for r in R if r["dataset"] == ds and r["dataset_model_loss"][1] == l]
        m = max(len(c_) for c_ in cur); A = np.full((len(cur), m), np.nan)
        for i, c_ in enumerate(cur): A[i, :len(c_)] = c_
        ok = (~np.isnan(A)).sum(0) >= 3
        ax[2].plot(np.arange(1, m + 1)[ok], np.nanmean(A, 0)[ok], color=c, ls=ls_, label=f"{NM[l]}, {ds}")
ax[2].set_xlabel("epoch"); ax[2].set_ylabel("learned $\\nu$"); ax[2].set_title("(c) Learned degrees of freedom", fontsize=9.5); ax[2].legend(fontsize=6.5, frameon=False, ncol=2)
save("fig_dynamics")
# H. coverage / reliability
pa = pd.read_csv("results_e_prob_all.csv")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4)); lv = [50, 80, 90, 95]
for l, kind, ls_ in [("mse", "posthoc_gauss_full", "--"), ("fredf_off", "posthoc_gauss_full", "--"), ("timeo1_off", "posthoc_gauss_full", "--"), ("wst", "native_t", "-"), ("wst_spec", "native_t", "-"), ("ar_t2", "native_t", "-")]:
    q = pa[(pa.loss == l) & (pa.kind == kind)][[f"cov{v}" for v in lv]].mean() * 100
    ax[0].plot(lv, q.values, ls_, marker="o", color=COL[l], label=NM[l] + (" + post-hoc Gaussian" if kind != "native_t" else " (native $t$)"))
    ax[1].plot(lv, q.values - np.array(lv), ls_, marker="o", color=COL[l])
ax[0].plot([45, 98], [45, 98], color="k", lw=.7); ax[0].set_xlabel("nominal coverage (%)"); ax[0].set_ylabel("empirical coverage (%)"); ax[0].set_title("(a) Reliability of central intervals", fontsize=9.5); ax[0].legend(fontsize=6.5, frameon=False)
ax[1].axhline(0, color="k", lw=.7); ax[1].set_xlabel("nominal coverage (%)"); ax[1].set_ylabel("coverage error (pp)"); ax[1].set_title("(b) Coverage error (0 = perfectly calibrated)", fontsize=9.5)
save("fig_coverage")
# I. cost vs accuracy
c = pd.read_csv("results_e_cost.csv"); acc = g.groupby("loss").mse.mean()
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for _, r in c.iterrows():
    l = r["loss"]
    if l not in acc: continue
    ax.scatter(r["ms_per_step"], acc[l], s=60, color=COL.get(l, "k"), zorder=3); ax.annotate(f"{NM.get(l,l)} ({int(r['loss_params_per_channel']) if l!='wst' else 4656} p.)", (r["ms_per_step"], acc[l]), textcoords="offset points", xytext=(5, 3), fontsize=7)
ax.set_xlabel("training time per step (ms, DLinear, 2-core CPU)"); ax.set_ylabel("mean test MSE (8 settings)"); ax.set_title("Accuracy versus training cost", fontsize=9.5)
save("fig_cost")
# K. per-horizon-step error and Student-t weights (seed 0, DLinear)
P = json.load(open("/home/claude/phase4/perstep.json"))
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.4))
for k, ds in enumerate(["ETTh1", "ETTh2"]):
    for l in ["mse", "fredf_off", "timeo1_off", "wst", "wst_spec", "ar_t2"]:
        v = np.asarray(P[f"{ds}|{l}"]["step_mse"]); ax[k].plot(np.arange(1, 97), v, color=COL[l], label=NM[l], lw=1.8 if l in ("wst", "wst_spec", "ar_t2") else 1.1)
    ax[k].set_xlabel("horizon step h"); ax[k].set_ylabel("test MSE at step h"); ax[k].set_title(f"({'ab'[k]}) Error per horizon step, {ds} DLinear (seed 0)", fontsize=9.5)
ax[0].legend(fontsize=7, frameon=False)
w = np.asarray(P["ETTh2|ar_t2"]["weights"]); e = np.asarray(P["ETTh2|ar_t2"]["win_mse"])
ax[2].scatter(e, w, s=3, alpha=0.25, color="#2f9e44"); ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].axhline(1, color="k", lw=.7, ls=":")
ax[2].set_xlabel("training-window residual MSE (log)"); ax[2].set_ylabel("Student-$t$ weight $(\\nu+H)/(\\nu+\\delta)$")
ax[2].set_title(f"(c) ETTh2 training windows, WST-AR(2): large-error windows\nare down-weighted ({(w<0.5).mean()*100:.1f}% of windows get weight < 0.5)", fontsize=9)
save("fig_perstep_weights")
