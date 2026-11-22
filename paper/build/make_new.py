"""Tables and figures for the new experiments (Kaggle runs of Notebooks C, D, F and the complete notebook).
Every number is computed from the raw per-run JSON files in new_results/ (no hand-typed values)."""
import json, glob, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, friedmanchisquare, rankdata

B = "/home/claude/phase4/new_results/"; OUT = "/home/claude/phase4/paper/tables/"; FIG = "/home/claude/phase4/paper/figs/"
NUM = {}
def w(name, s): open(OUT + name, "w").write(s + "\n")
def sg(x): return f"${x:+.2f}$"
def pf(p): return "--" if pd.isna(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")
def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return adj
def load(sub):
    rows = []
    for f in glob.glob(B + sub + "/*.json"):
        d = json.load(open(f)); d.pop("hist", None); rows.append(d)
    return pd.DataFrame(rows)
def wil(a, b):
    try: return wilcoxon(a, b, zero_method="zsplit").pvalue
    except ValueError: return np.nan

plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})
C_OURS, C_BASE, C_MSE = "#d9622b", "#8c8c8c", "#3b3b3b"

# =====================================================================================
# (1) Eight-dataset benchmark (Notebook C, Part 3): 8 datasets x 2 backbones x 10 losses x 3 seeds
U = load("results_up")
DSN = {"ETTh1": "ETTh1", "ETTh2": "ETTh2", "ETTm1": "ETTm1", "ETTm2": "ETTm2", "weather": "Weather", "exchange_rate": "Exchange",
       "electricity": "Electricity", "traffic": "Traffic"}
DS_ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "exchange_rate", "electricity", "traffic"]
BASE = ["mse", "fredf_off", "timeo1_off", "ps", "dbloss"]; OURS = ["wst_spec", "ar_t2", "ar_t2+warm", "ar_t2+warm+cool", "wst_sar"]
LN = {"mse": "MSE", "fredf_off": "FreDF$^\\dagger$", "timeo1_off": "Time-o1$^\\dagger$", "ps": "PS$^\\S$", "dbloss": "DBLoss$^\\S$",
      "wst_spec": "WST-S", "ar_t2": "AR(2)", "ar_t2+warm": "AR(2)+W", "ar_t2+warm+cool": "AR(2)+WC", "wst_sar": "WST-SAR"}
LNP = {k: v.replace("$^\\dagger$", "").replace("$^\\S$", "") for k, v in LN.items()}
ORDER = BASE + OURS
NUM["bench_runs"] = len(U); NUM["bench_seeds"] = int(U.seed.nunique())
rows = []; rank_tab = {}
for mdl, mlab in [("dlinear", "DLinear"), ("dlinear_revin", "DLinear + RevIN")]:
    S = U[U.model == mdl]
    T = S.pivot_table(index="dataset", columns="loss", values="test_mse").reindex(DS_ORDER)[ORDER]
    rows.append(f"\\multicolumn{{11}}{{l}}{{\\emph{{{mlab}}}}}\\\\")
    for ds, r in T.iterrows():
        o = r.sort_values(); b1, b2 = o.index[0], o.index[1]
        cells = [(f"\\textbf{{{r[l]:.4f}}}" if l == b1 else f"\\underline{{{r[l]:.4f}}}" if l == b2 else f"{r[l]:.4f}") for l in ORDER]
        rows.append(f"{DSN[ds]} & " + " & ".join(cells) + " \\\\")
    # ranks: dataset level (8 blocks) and dataset x seed level (24 blocks)
    rk8 = pd.DataFrame([rankdata(v) for v in T.values], columns=ORDER).mean()
    P = S.pivot_table(index=["dataset", "seed"], columns="loss", values="test_mse")[ORDER]
    rk24 = pd.DataFrame([rankdata(v) for v in P.values], columns=ORDER).mean()
    f8 = friedmanchisquare(*[T[c] for c in ORDER]).pvalue; f24 = friedmanchisquare(*[P[c] for c in ORDER]).pvalue
    rank_tab[mdl] = dict(rk8=rk8, rk24=rk24, f8=f8, f24=f24, T=T, P=P)
    rows.append(f"\\emph{{avg.\\ rank}} & " + " & ".join(f"{rk8[l]:.2f}" for l in ORDER) + " \\\\")
    rows.append("\\midrule")
    bo, bb = T[OURS].min(axis=1), T[BASE].min(axis=1)
    NUM[f"bench|{mdl}|ours_best_on"] = int((bo < bb).sum()); NUM[f"bench|{mdl}|friedman8"] = float(f8); NUM[f"bench|{mdl}|friedman24"] = float(f24)
    NUM[f"bench|{mdl}|rank8"] = rk8.round(2).to_dict(); NUM[f"bench|{mdl}|rank24"] = rk24.round(2).to_dict()
w("bench.tex", "\n".join(rows[:-1]))
# paired statistics of the main variant (AR(2)+WC) and WST-S vs each baseline, 24 (dataset, seed) pairs per backbone
rows = []
for mdl, mlab in [("dlinear", "DLinear"), ("dlinear_revin", "DLinear + RevIN")]:
    P = rank_tab[mdl]["P"]
    for o in ["ar_t2+warm+cool", "wst_spec"]:
        ps, out = [], []
        for b in BASE:
            d = (P[o] / P[b] - 1) * 100
            ps.append(wil(P[o], P[b])); out.append((b, d.mean(), d.median(), int((P[o] < P[b]).sum()), len(d)))
        ph = holm(ps)
        for (b, dm, dmed, won, n), p in zip(out, ph):
            rows.append(f"{mlab if (o=='ar_t2+warm+cool' and b=='mse') else ''} & {LN[o] if b=='mse' else ''} & {LN[b]} & {sg(dm)} & {sg(dmed)} & {won}/{n} & {pf(p)} \\\\")
            NUM[f"bench|{mdl}|{o}|{b}"] = dict(mean=round(dm, 2), median=round(dmed, 2), won=won, n=n, p_holm=float(p))
        rows.append("\\cmidrule(lr){2-7}" if o == "ar_t2+warm+cool" else "\\midrule")
w("bench_stats.tex", "\n".join(rows[:-1]))

# figure: average ranks over the 24 (dataset, seed) blocks, both backbones
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True)
for ax, (mdl, mlab) in zip(axs, [("dlinear", "(a) DLinear"), ("dlinear_revin", "(b) DLinear + RevIN")]):
    rk = rank_tab[mdl]["rk24"].sort_values(ascending=False)
    cols = [C_OURS if l in OURS else (C_MSE if l == "mse" else C_BASE) for l in rk.index]
    ax.barh(range(len(rk)), rk.values, color=cols, height=0.62)
    ax.set_yticks(range(len(rk))); ax.set_yticklabels([LNP[l] for l in rk.index])
    for i, v in enumerate(rk.values): ax.text(v + 0.08, i, f"{v:.2f}", va="center", fontsize=7.5, color="#333333")
    ax.set_title(f"{mlab}   Friedman $p$ = {rank_tab[mdl]['f24']:.1e}", fontsize=8.5, loc="left")
    ax.set_xlim(0, 10.5); ax.set_xlabel("average rank (1 = best)"); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(FIG + "fig_bench_rank.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# =====================================================================================
# (2) State-of-the-art backbones in Time-Series-Library (Notebook F): official scripts, 4 losses, H in {96,...,720}
F = load("results_F")
LF = ["MSE", "FREDF", "WST_AR", "WST_AR_WC"]; LFN = {"MSE": "MSE", "FREDF": "FreDF", "WST_AR": "WST-AR(2)", "WST_AR_WC": "WST-AR(2)+WC"}
BB = ["iTransformer", "PatchTST", "TimeMixer", "DLinear"]; FDS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Exchange"]
NUM["tslib_runs"] = len(F); NUM["tslib_hours"] = round(F.seconds.sum() / 3600, 1)
Mall = F.pivot_table(index=["model", "dataset", "horizon"], columns="loss", values="mse")[LF].dropna()
Aall = F.pivot_table(index=["model", "dataset", "horizon"], columns="loss", values="mae")[LF].dropna()
NUM["tslib_settings"] = len(Mall)
rows = []
for bb in BB:
    M = Mall.loc[bb]; A = Aall.loc[bb]
    for ds in FDS:
        if ds not in M.index.get_level_values(0): continue
        m = M.loc[ds].mean(); a = A.loc[ds].mean(); b = m.idxmin(); ba = a.idxmin()
        adapted = F[(F.model == bb) & (F.dataset == ds)].script.str.contains("adapted").any()
        rows.append(f"{bb if ds=='ETTh1' else ''} & {ds}{'$^\\ast$' if adapted else ''} & " +
                    " & ".join((f"\\textbf{{{m[l]:.4f}}}" if round(m[l], 4) == round(m.min(), 4) else f"{m[l]:.4f}") for l in LF) + " & " +
                    " & ".join((f"\\textbf{{{a[l]:.4f}}}" if round(a[l], 4) == round(a.min(), 4) else f"{a[l]:.4f}") for l in LF) + " \\\\")
    rows.append("\\midrule")
w("tslib.tex", "\n".join(rows[:-1]))
rows = []
for bb in BB + ["All"]:
    M = Mall if bb == "All" else Mall.loc[bb]; A = Aall if bb == "All" else Aall.loc[bb]
    rk = pd.DataFrame([rankdata(v) for v in M.values], columns=LF).mean(); fr = friedmanchisquare(*[M[c] for c in LF]).pvalue
    stats = {}
    for b in ["MSE", "FREDF"]:
        d = (M["WST_AR_WC"] / M[b] - 1) * 100; da = (A["WST_AR_WC"] / A[b] - 1) * 100
        stats[b] = (d.mean(), int((M["WST_AR_WC"] < M[b]).sum()), wil(M["WST_AR_WC"], M[b]), da.mean())
    best = M.idxmin(1).value_counts().reindex(LF).fillna(0).astype(int)
    lab = f"\\textbf{{All}}" if bb == "All" else bb
    rows.append(f"{lab} & {len(M)} & " + " & ".join(f"{rk[l]:.2f}" for l in LF) + f" & {sg(stats['MSE'][0])} ({stats['MSE'][1]}) & {pf(stats['MSE'][2])} & "
                f"{sg(stats['FREDF'][0])} ({stats['FREDF'][1]}) & {pf(stats['FREDF'][2])} & {best['WST_AR_WC']} \\\\")
    NUM[f"tslib|{bb}"] = dict(n=len(M), rank=rk.round(2).to_dict(), friedman=float(fr), best=best.to_dict(),
                              vsMSE=dict(mean=round(stats["MSE"][0], 2), won=stats["MSE"][1], p=float(stats["MSE"][2]), mae=round(stats["MSE"][3], 2)),
                              vsFreDF=dict(mean=round(stats["FREDF"][0], 2), won=stats["FREDF"][1], p=float(stats["FREDF"][2]), mae=round(stats["FREDF"][3], 2)))
    for o in ["WST_AR"]:
        for b in ["MSE", "FREDF"]:
            d = (M[o] / M[b] - 1) * 100; NUM[f"tslib|{bb}|{o}|{b}"] = dict(mean=round(d.mean(), 2), won=int((M[o] < M[b]).sum()), p=float(wil(M[o], M[b])))
    if bb == "All": pass
    else: rows[-1] = rows[-1]
    if bb == "DLinear": rows.append("\\midrule")
w("tslib_stats.tex", "\n".join(rows))
# full per-horizon table for the appendix (two halves)
for part, bbs in [("a", ["iTransformer", "PatchTST"]), ("b", ["TimeMixer", "DLinear"])]:
    rows = []
    for bb in bbs:
        M = Mall.loc[bb]
        for (ds, h), r in M.iterrows():
            b = r.idxmin()
            rows.append(f"{bb if (ds, h) == M.index[0] else ''} & {ds if h == M.loc[ds].index[0] else ''} & {h} & " +
                        " & ".join((f"\\textbf{{{r[l]:.4f}}}" if round(r[l], 4) == round(r.min(), 4) else f"{r[l]:.4f}") for l in LF) + " \\\\")
        rows.append("\\midrule")
    w(f"tslib_full_{part}.tex", "\n".join(rows[:-1]))
# PatchTST incomplete runs (ETTm2 without WST_AR_WC etc.)
NUM["tslib_patchtst_datasets"] = sorted(Mall.loc["PatchTST"].index.get_level_values(0).unique().tolist())
NUM["tslib_wallclock_iTransformer"] = F[F.model == "iTransformer"].groupby("loss").seconds.sum().to_dict()

# figure: heatmap of % change vs MSE (mean over horizons) per backbone x dataset for FreDF, WST-AR, WST-AR+WC
lab_rows, vals = [], []
for bb in BB:
    M = Mall.loc[bb]
    for ds in FDS:
        if ds not in M.index.get_level_values(0): continue
        m = M.loc[ds]; vals.append([((m[l] / m["MSE"] - 1) * 100).mean() for l in ["FREDF", "WST_AR", "WST_AR_WC"]]); lab_rows.append(f"{bb} · {ds}")
V = np.array(vals)
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
cmap = LinearSegmentedColormap.from_list("div", ["#2b6cb0", "#9cc3e6", "#f2f2f2", "#f4a582", "#b2182b"])
fig, ax = plt.subplots(figsize=(3.45, 6.6))
im = ax.imshow(np.clip(V, -10, 10), cmap=cmap, norm=TwoSlopeNorm(0, -10, 10), aspect="auto")
for i in range(V.shape[0]):
    for j in range(V.shape[1]):
        ax.text(j, i, (f"{V[i,j]:+.1f}" if abs(V[i,j]) >= 0.05 else "0.0"), ha="center", va="center", fontsize=6.6, color="white" if abs(V[i,j]) > 8 else "#111111")
ax.set_xticks(range(3)); ax.set_xticklabels(["FreDF", "AR(2)", "AR(2)+WC"], fontsize=7.5); ax.xaxis.tick_top()
ax.set_yticks(range(len(lab_rows))); ax.set_yticklabels(lab_rows, fontsize=6.8); ax.grid(False)
for k in np.cumsum([sum(1 for d in FDS if d in Mall.loc[b].index.get_level_values(0)) for b in BB])[:-1]:
    ax.axhline(k - 0.5, color="white", lw=2.2)
cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.035, pad=0.02, aspect=30); cb.set_label("% change of test MSE vs. MSE (colour clipped at ±10)", fontsize=6.8); cb.ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(FIG + "fig_tslib_heat.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# =====================================================================================
# (3) Kaggle re-runs of Notebook C (main comparison, 5 seeds) and Notebook D (ablation)
Mn = load("results_main")
P = Mn.pivot_table(index=["dataset", "model", "seed"], columns="loss", values="test_mse")
NUM["rerunC_runs"] = len(Mn); NUM["rerunC_mean"] = Mn.groupby("loss").test_mse.mean().round(4).to_dict()
for o in ["wst", "wst_spec", "ar_t2"]:
    for b in ["mse", "fredf_off", "timeo1_off", "distdf_off"]:
        d = (P[o] / P[b] - 1) * 100
        NUM[f"rerunC|{o}|{b}"] = dict(mean=round(d.mean(), 2), won=int((P[o] < P[b]).sum()), n=len(d), p=float(wil(P[o], P[b])))
Rb = load("results_rob")
NUM["rerunC_rob"] = Rb.groupby(["loss", "kind"]).test_mse.mean().round(4).unstack().to_dict()
Ab = load("results_abl"); NUM["rerunD_runs"] = len(Ab)
def cmpA(a, b, st="clean"):
    S = Ab[Ab.setting == st]; Q = S.pivot_table(index=["dataset", "model", "seed"], columns="loss", values="test_mse")[[a, b]].dropna()
    d = (Q[a] / Q[b] - 1) * 100; return dict(mean=round(d.mean(), 2), won=int((Q[a] < Q[b]).sum()), n=len(Q), p=float(wil(Q[a], Q[b])))
pairs = [("wst_iso", "abl_g_iso"), ("wst_diag", "abl_g_diag"), ("wst_spec", "abl_g_spec"), ("ar_t2", "abl_g_ar2"), ("wst", "wgauss"),
         ("wst_sar", "wst_sar_g"), ("wst_spec", "wst_iso"), ("ar_t2", "wst_iso"), ("wst", "abl_t_full_nu3"), ("wst", "abl_t_full_nu10"),
         ("wst", "abl_t_full_nu30"), ("wst_spec", "abl_t_spec_nold"), ("wst", "abl_t_full_nold"), ("ar_t2", "abl_t_ar2_nold"),
         ("abl_t_ar1", "ar_t2"), ("ar_t4", "ar_t2"), ("ar_t", "ar_t2"), ("ar_t16", "ar_t2"), ("wst_sar", "ar_t2"), ("abl_g_iso", "mse")]
RD = {f"{a}|{b}": cmpA(a, b) for a, b in pairs}
RD["contam|ar_t2|mse"] = cmpA("ar_t2", "mse", "contam"); RD["contam|wst|mse"] = cmpA("wst", "mse", "contam")
RD["fixed|ar_t2|mse"] = cmpA("ar_t2", "mse", "fixed"); RD["fixed|wst|mse"] = cmpA("wst", "mse", "fixed")
NUM["rerunD"] = RD
# compact table of the D re-run (paired factor effects)
lab = {"wst_iso|abl_g_iso": "Student-$t$ vs.\\ Gaussian, isotropic", "wst_diag|abl_g_diag": "Student-$t$ vs.\\ Gaussian, diagonal",
       "wst_spec|abl_g_spec": "Student-$t$ vs.\\ Gaussian, spectral", "ar_t2|abl_g_ar2": "Student-$t$ vs.\\ Gaussian, AR(2)",
       "wst|wgauss": "Student-$t$ vs.\\ Gaussian, full", "wst_sar|wst_sar_g": "Student-$t$ vs.\\ Gaussian, SAR",
       "wst_spec|wst_iso": "spectral vs.\\ isotropic ($t$)", "ar_t2|wst_iso": "AR(2) vs.\\ isotropic ($t$)",
       "wst|abl_t_full_nu3": "learned $\\nu$ vs.\\ $\\nu=3$", "wst|abl_t_full_nu10": "learned $\\nu$ vs.\\ $\\nu=10$", "wst|abl_t_full_nu30": "learned $\\nu$ vs.\\ $\\nu=30$",
       "wst_spec|abl_t_spec_nold": "with vs.\\ without $\\log|\\Sigma|$, spectral", "wst|abl_t_full_nold": "with vs.\\ without $\\log|\\Sigma|$, full",
       "ar_t2|abl_t_ar2_nold": "with vs.\\ without $\\log|\\Sigma|$, AR(2)", "abl_t_ar1|ar_t2": "AR(1) vs.\\ AR(2)", "ar_t4|ar_t2": "AR(4) vs.\\ AR(2)",
       "ar_t|ar_t2": "AR(8) vs.\\ AR(2)", "ar_t16|ar_t2": "AR(16) vs.\\ AR(2)", "wst_sar|ar_t2": "WST-SAR vs.\\ WST-AR(2)",
       "abl_g_iso|mse": "Gaussian isotropic vs.\\ MSE (sanity)", "contam|ar_t2|mse": "AR(2) vs.\\ MSE, 10\\,\\% contam.", "contam|wst|mse": "full WST vs.\\ MSE, 10\\,\\% contam.",
       "fixed|ar_t2|mse": "AR(2) vs.\\ MSE, fixed budget", "fixed|wst|mse": "full WST vs.\\ MSE, fixed budget"}
w("abl_rerun.tex", "\n".join(f"{lab[k]} & {sg(v['mean'])} & {v['won']}/{v['n']} & {pf(v['p'])} \\\\" for k, v in RD.items()))

# =====================================================================================
# (4) training cost measured in the Kaggle run of the complete notebook (banded AR whitening)
c = pd.read_csv(B + "cost_kaggle.csv")
CN = {"mse": "MSE", "fredf_off": "FreDF$^\\dagger$", "timeo1_off": "Time-o1$^\\dagger$", "distdf_off": "DistDF$^\\dagger$", "wgauss": "WG",
      "wst": "WST", "wst_spec": "WST-S", "ar_t2": "WST-AR(2)", "ar_t": "WST-AR(8)", "wst_sar": "WST-SAR", "ps": "PS$^\\S$", "dbloss": "DBLoss$^\\S$"}
w("cost.tex", "\n".join(f"{CN[r['loss']]} & {r['ms_per_step']:.3f} & {r['relative to MSE']:.2f} & {4656 if r['loss'] in ('wst','wgauss') else r['loss_params_per_channel']} \\\\" for _, r in c.iterrows()))
NUM["cost_rel"] = c.set_index("loss")["relative to MSE"].to_dict()
json.dump(NUM, open("/home/claude/phase4/numbers_new.json", "w"), indent=1, default=float)
print("done")

# =====================================================================================
# (5) cost-accuracy figure from the Kaggle runs (cost: complete notebook; accuracy: re-run of Notebook C, 4 clean settings x 5 seeds)
acc = Mn.groupby("loss").test_mse.mean(); cc = c.set_index("loss")
ls_ = ["mse", "fredf_off", "timeo1_off", "distdf_off", "wst", "wst_spec", "ar_t2"]
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for l in ls_:
    x, y = cc.loc[l, "ms_per_step"], acc[l]; ours = l in ("wst", "wst_spec", "ar_t2")
    ax.scatter(x, y, s=34, color=C_OURS if ours else (C_MSE if l == "mse" else C_BASE), zorder=3, edgecolor="white", linewidth=0.8)
    pp = 4656 if l == "wst" else int(cc.loc[l, "loss_params_per_channel"])
    off = {"mse": (4, 3), "distdf_off": (4, -9), "fredf_off": (-40, 5), "timeo1_off": (4, 3), "wst": (-6, 6), "wst_spec": (4, -11), "ar_t2": (2, -11)}[l]
    ax.annotate(f"{CN[l].replace('$^\\dagger$','')} ({pp})", (x, y), xytext=off, textcoords="offset points", fontsize=6.8, ha="right" if l == "wst" else "left")
ax.set_xlabel("training time per step (ms, Kaggle)"); ax.set_ylabel("mean test MSE (4 settings × 5 seeds)")
ax.set_xlim(0.3, 0.64); ax.set_ylim(0.329, 0.352)
fig.tight_layout(); fig.savefig(FIG + "fig_cost.png", dpi=220, bbox_inches="tight"); plt.close(fig)
print("cost fig done")
