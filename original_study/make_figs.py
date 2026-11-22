"""Aggregate results, make graphs and tables.  Usage: python make_figs.py"""
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

os.makedirs("figs", exist_ok=True)
LOSSES = ["mse", "fredf", "timeo1", "distdf", "wgauss", "wst"]
NAMES = {"mse": "MSE (DF)", "fredf": "FreDF-style", "timeo1": "Time-o1-style", "distdf": "DistDF-style",
         "wgauss": "WG-Loss (ours, Gaussian)", "wst": "WST-Loss (ours, Student-t)"}
COL = dict(zip(LOSSES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
MARK = dict(zip(LOSSES, ["o", "s", "^", "D", "P", "X"]))   # secondary encoding (colour is not the only cue)
INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold"})

rows = []
for f in glob.glob("results/*.json"):
    r = json.load(open(f)); rows.append(r)
df = pd.DataFrame([{k: r[k] for k in ["dataset", "setting", "model", "loss", "seed", "test_mse", "test_mae",
                                       "best_val_mse", "epochs_run", "best_epoch", "time_s"]} for r in rows])
hist = {(r["dataset"], r["setting"], r["model"], r["loss"], r["seed"]): r["hist"] for r in rows}
print("runs:", len(df))

# ---------------- summary tables ----------------
agg = (df.groupby(["dataset", "setting", "model", "loss"])
         .agg(n=("seed", "count"), mse=("test_mse", "mean"), mse_sd=("test_mse", "std"),
              mae=("test_mae", "mean"), mae_sd=("test_mae", "std"), val=("best_val_mse", "mean"),
              epochs=("epochs_run", "mean"), sec_per_epoch=("time_s", lambda s: np.nan)).reset_index())
spe = df.assign(spe=df.time_s / df.epochs_run).groupby(["dataset", "setting", "model", "loss"]).spe.mean()
agg["sec_per_epoch"] = [spe[(a, b, c, d)] for a, b, c, d in zip(agg.dataset, agg.setting, agg.model, agg.loss)]
# paired comparison with MSE, same seed
pair = []
for (ds, st, mo), g in df.groupby(["dataset", "setting", "model"]):
    base = g[g.loss == "mse"].set_index("seed").test_mse
    for lo in LOSSES[1:]:
        h = g[g.loss == lo].set_index("seed").test_mse
        common = base.index.intersection(h.index)
        if len(common) == 0:
            continue
        d = (h[common] - base[common])
        pair.append({"dataset": ds, "setting": st, "model": mo, "loss": lo, "n": len(common),
                     "delta_mse_mean": d.mean(), "delta_pct": 100 * d.mean() / base[common].mean(),
                     "seeds_better": int((d < 0).sum())})
pair = pd.DataFrame(pair)
agg.to_csv("results_summary.csv", index=False); pair.to_csv("results_paired_vs_mse.csv", index=False)

# ---------------- helper ----------------
def curves(ds, st, mo, lo, key):
    hs = [hist[k][key] for k in hist if k[:4] == (ds, st, mo, lo)]
    if not hs:
        return None
    T = max(len(h) for h in hs)
    M = np.full((len(hs), T), np.nan)
    for i, h in enumerate(hs):
        M[i, :len(h)] = [np.nan if v is None else v for v in h]
    return M

def legend(fig, y=-0.02, losses=LOSSES):
    hs = [plt.Line2D([], [], color=COL[l], marker=MARK[l], lw=1.8, ms=6) for l in losses]
    fig.legend(hs, [NAMES[l] for l in losses], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, y))

DS = [d for d in ["ETTh1", "ETTh2"] if d in df.dataset.unique()]
MO = ["dlinear", "mlp"]
MN = {"dlinear": "DLinear", "mlp": "MLP"}

# ---------------- Fig 1: validation curves ----------------
fig, axes = plt.subplots(len(DS), 2, figsize=(9, 3.4 * len(DS)), squeeze=False)
for i, ds in enumerate(DS):
    for j, mo in enumerate(MO):
        ax = axes[i, j]
        for lo in LOSSES:
            M = curves(ds, "clean", mo, lo, "val_mse")
            if M is None:
                continue
            ok = (~np.isnan(M)).sum(0) >= max(2, int(0.6 * M.shape[0]))
            x = np.arange(1, M.shape[1] + 1)[ok]
            ax.plot(x, np.nanmean(M, 0)[ok], color=COL[lo], marker=MARK[lo], ms=3.5, lw=1.8)
        ax.set_title(f"{ds} – {MN[mo]} (clean labels)"); ax.set_xlabel("epoch"); ax.set_ylabel("validation MSE")
        lo_, hi_ = ax.get_ylim()
        base = curves(ds, "clean", mo, "mse", "val_mse")
        top = np.nanmax(base) * 1.04 if base is not None else hi_
        wg = curves(ds, "clean", mo, "wgauss", "val_mse")
        if wg is not None and np.nanmax(np.nanmean(wg, 0)) > top * 1.15:
            ax.set_ylim(lo_ if lo_ > 0 else 0, top)
            ax.text(0.98, 0.95, f"WG-Loss diverges (peak mean val MSE {np.nanmax(np.nanmean(wg, 0)):.2f}, off scale)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
legend(fig, y=0.0); fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig("figs/fig1_validation_curves.png", dpi=170); plt.close(fig)

# ---------------- Fig 2: training objectives (own scale), ETTh1 DLinear ----------------
ds0 = DS[0]
fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.2))
for ax, lo in zip(axes.ravel(), LOSSES):
    M = curves(ds0, "clean", "dlinear", lo, "train_loss")
    if M is None:
        continue
    x = np.arange(1, M.shape[1] + 1)
    ax.fill_between(x, np.nanmin(M, 0), np.nanmax(M, 0), color=COL[lo], alpha=0.18, lw=0)
    ax.plot(x, np.nanmean(M, 0), color=COL[lo], marker=MARK[lo], ms=3.5, lw=1.8)
    ax.set_title(NAMES[lo].split(" (")[0] + (" (ours)" if lo in ("wgauss", "wst") else ""), fontsize=9)
    ax.set_xlabel("epoch"); ax.set_ylabel("training objective")
fig.suptitle(f"Training objective per epoch – {ds0}, DLinear, clean labels (mean, min–max over seeds; each panel has its own scale)",
             fontsize=9, color=INK2)
fig.tight_layout(); fig.savefig("figs/fig2_training_objectives.png", dpi=170); plt.close(fig)

# ---------------- Fig 3/4: test MSE dot plots ----------------
def dotplot(setting, fname, title):
    fig, axes = plt.subplots(len(DS), 2, figsize=(9.5, 3.4 * len(DS)), squeeze=False)
    for i, ds in enumerate(DS):
        for j, mo in enumerate(MO):
            ax = axes[i, j]
            for k, lo in enumerate(LOSSES):
                v = df[(df.dataset == ds) & (df.setting == setting) & (df.model == mo) & (df.loss == lo)].test_mse.values
                if len(v) == 0:
                    continue
                ax.scatter(np.full(len(v), k) + np.linspace(-0.12, 0.12, len(v)), v, s=9, color=COL[lo], alpha=0.35, lw=0)
                ax.errorbar(k, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, color=COL[lo], marker=MARK[lo],
                            ms=7, lw=1.8, capsize=3, mec=SURF, mew=1.2)
            ax.set_xticks(range(len(LOSSES))); ax.set_xticklabels(["MSE", "FreDF", "Time-o1", "DistDF", "WG", "WST"], fontsize=8)
            ax.set_title(f"{ds} – {MN[mo]}"); ax.set_ylabel("test MSE (standardised)")
    fig.suptitle(title, fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(fname, dpi=170); plt.close(fig)

dotplot("clean", "figs/fig3_test_mse_clean.png", "Test MSE, horizon 96, clean training labels (mean ± s.d. over seeds; small dots = individual seeds)")
if (df.setting == "contam").any():
    dotplot("contam", "figs/fig4_test_mse_contaminated.png",
            "Test MSE when 10% of training windows have corrupted labels (clean validation/test; mean ± s.d.)")

# ---------------- Fig 5: nu trajectory ----------------
if "wst" in df.loss.unique():
    fig, axes = plt.subplots(len(DS), 2, figsize=(9, 3.0 * len(DS)), squeeze=False)
    for i, ds in enumerate(DS):
        for j, mo in enumerate(MO):
            ax = axes[i, j]
            for st, c, lab in [("clean", "#2a78d6", "clean labels"), ("contam", "#eb6834", "10% corrupted labels")]:
                M = curves(ds, st, mo, "wst", "nu")
                if M is None:
                    continue
                ok = (~np.isnan(M)).sum(0) >= max(2, int(0.6 * M.shape[0]))
                x = np.arange(1, M.shape[1] + 1)[ok]
                ax.plot(x, np.nanmean(M, 0)[ok], color=c, lw=1.8, marker="o" if st == "clean" else "s", ms=3.5, label=lab)
            ax.set_title(f"{ds} – {MN[mo]}"); ax.set_xlabel("epoch"); ax.set_ylabel("learned degrees of freedom ν")
            ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig("figs/fig5_learned_nu.png", dpi=170); plt.close(fig)

# ---------------- Fig 6 + diagnostics: residual correlation ----------------
def mean_corr(arr):                       # arr (n, C, H) -> (H,H) mean over channels of correlation matrices
    cs = [np.corrcoef(arr[:, c, :].T) for c in range(arr.shape[1])]
    return np.mean(cs, 0)

def offdiag(Cm):
    H = Cm.shape[0]
    return float(np.abs(Cm[~np.eye(H, dtype=bool)]).mean())

diag = []
cm = {}
for ds in DS:
    for lo in LOSSES:
        f = f"artifacts/{ds}_clean_dlinear_{lo}_s0.npz"
        if not os.path.exists(f):
            continue
        a = np.load(f)
        Cr = mean_corr(a["resid"]); cm[(ds, lo, "resid")] = Cr
        row = {"dataset": ds, "loss": lo, "mean_abs_offdiag_corr_residual": offdiag(Cr)}
        if "white" in a:
            Cw = mean_corr(a["white"]); cm[(ds, lo, "white")] = Cw
            row["mean_abs_offdiag_corr_whitened"] = offdiag(Cw)
        diag.append(row)
diag = pd.DataFrame(diag); diag.to_csv("results_residual_correlation.csv", index=False)
cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f1f0ec", "#eb6834"])
if cm:
    ds = DS[0]
    panels = [(("mse", "resid"), "MSE-trained: raw residuals"), (("wst", "resid"), "WST-trained: raw residuals"),
              (("wst", "white"), "WST-trained: whitened residuals $L^{-1}r$")]
    panels = [(k, t) for k, t in panels if (ds, *k) in cm]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels) + 0.8, 3.4), squeeze=False)
    for ax, (k, t) in zip(axes[0], panels):
        im = ax.imshow(cm[(ds, *k)], cmap=cmap, vmin=-1, vmax=1)
        ax.set_title(t, fontsize=8.5); ax.set_xlabel("horizon step"); ax.set_ylabel("horizon step"); ax.grid(False)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="correlation")
    fig.suptitle(f"Correlation of test residuals across the 96 forecast steps – {ds}, DLinear, seed 0", fontsize=9, color=INK2)
    fig.savefig("figs/fig6_residual_correlation.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---------------- ablation table ----------------
abl = df[(df.setting == "clean") & df.loss.isin(["mse", "wst_iso", "wst_diag", "wst"])]
abl_t = (abl.groupby(["dataset", "model", "loss"]).agg(n=("seed", "count"), mse=("test_mse", "mean"), sd=("test_mse", "std"),
                                                       val=("best_val_mse", "mean")).reset_index())
abl_t.to_csv("results_ablation.csv", index=False)

# ---------------- text summary ----------------
with open("results_summary.md", "w") as f:
    for st in ["clean", "contam"]:
        for ds in DS:
            for mo in MO:
                sub = agg[(agg.setting == st) & (agg.dataset == ds) & (agg.model == mo)]
                if sub.empty:
                    continue
                f.write(f"\n### {ds} {MN[mo]} ({st})\n\n| loss | n | test MSE | test MAE | best val MSE | Δ test vs MSE (%) | seeds better | s/epoch |\n|---|---|---|---|---|---|---|---|\n")
                for lo in LOSSES:
                    r = sub[sub.loss == lo]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    p = pair[(pair.dataset == ds) & (pair.setting == st) & (pair.model == mo) & (pair.loss == lo)]
                    dp = f"{p.delta_pct.iloc[0]:+.2f}" if len(p) else "–"
                    sb = f"{p.seeds_better.iloc[0]}/{p.n.iloc[0]}" if len(p) else "–"
                    f.write(f"| {NAMES[lo]} | {int(r.n)} | {r.mse:.4f} ± {r.mse_sd:.4f} | {r.mae:.4f} ± {r.mae_sd:.4f} | {r.val:.4f} | {dp} | {sb} | {r.sec_per_epoch:.2f} |\n")
    if len(abl_t):
        f.write("\n### Ablation of the covariance structure (Student-t NLL, clean labels)\n\n| dataset | model | loss | n | test MSE | best val MSE |\n|---|---|---|---|---|---|\n")
        names = {"mse": "MSE", "wst_iso": "Student-t, isotropic Σ=σ²I", "wst_diag": "Student-t, diagonal Σ", "wst": "Student-t, full Σ (WST)"}
        for _, r in abl_t.iterrows():
            f.write(f"| {r.dataset} | {MN[r.model]} | {names[r.loss]} | {int(r.n)} | {r.mse:.4f} ± {r.sd:.4f} | {r.val:.4f} |\n")
    if len(diag):
        f.write("\n### Residual correlation diagnostics (seed 0, DLinear, clean)\n\n" + diag.to_markdown(index=False) + "\n")
print(open("results_summary.md").read())
