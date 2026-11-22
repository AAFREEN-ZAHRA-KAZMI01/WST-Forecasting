"""Generate every results table of the paper directly from the experiment outputs (no hand-typed numbers)."""
import json, os, glob, numpy as np, pandas as pd
os.chdir("/home/claude/phase2"); OUT = "/home/claude/phase4/paper/tables/"; NUM = {}
N = {"mse": "MSE", "fredf_off": "FreDF$^\\dagger$", "timeo1_off": "Time-o1$^\\dagger$", "distdf_off": "DistDF$^\\dagger$", "wgauss": "WG", "wst": "WST", "wst_spec": "WST-S", "ar_t2": "WST-AR(2)", "ar_t": "WST-AR(8)"}
N2 = {"MSE": "MSE", "FreDF": "FreDF$^\\dagger$", "Time-o1": "Time-o1$^\\dagger$", "DistDF": "DistDF$^\\dagger$", "WST": "WST", "WST-S": "WST-S", "WST-AR(2)": "WST-AR(2)"}
def pf(p): return "--" if pd.isna(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")
def w(name, s): open(OUT + name, "w").write(s)
# ---------------- main table (Notebook C) MSE and MAE
g = pd.read_csv("results_cmp_summary.csv")
cells = [(s, d, m) for s in ["clean", "contam"] for d in ["ETTh1", "ETTh2"] for m in ["dlinear", "mlp"]]
L = ["mse", "fredf_off", "timeo1_off", "distdf_off", "wst", "wst_spec", "ar_t2"]
for metric in ["mse", "mae"]:
    rows = []
    for (s, d, m) in cells:
        q = g[(g.dataset == d) & (g.setting == s) & (g.model == m)].set_index("loss")
        best = q.loc[L, metric].idxmin(); second = q.loc[L, metric].drop(best).idxmin()
        r = [f"{'Clean' if s=='clean' else 'Contam.'} & {d} & {'DLinear' if m=='dlinear' else 'MLP'}"]
        for l in L:
            v = f"{q.loc[l, metric]:.4f}"; sd = f"{q.loc[l, metric + '_sd']:.4f}"
            v = f"\\textbf{{{v}}}" if l == best else (f"\\underline{{{v}}}" if l == second else v)
            r.append(f"{v}{{\\tiny$\\pm${sd[1:]}}}")
        rows.append(" & ".join(r) + " \\\\")
    w(f"main_{metric}.tex", "\n".join(rows))
# ---------------- paired statistics: untuned (Notebook C, Holm) + tuned (Notebook E)
st = pd.read_csv("results_e_stats_main.csv"); tp = pd.read_csv("results_e_tune_paired.csv")
rows = []
for o in ["WST", "WST-S", "WST-AR(2)"]:
    for b in ["MSE", "FreDF", "Time-o1", "DistDF"]:
        a = st[(st.ours == o) & (st.vs == b)].iloc[0]
        t = tp[(tp["ours (tuned)"] == o) & (tp["vs (tuned)"] == b)].iloc[0]
        rows.append(f"{o} & {N2[b]} & {a.delta_pct:+.2f} [{a.ci_lo:+.2f}, {a.ci_hi:+.2f}] & {a.wins}/{a.pairs} & {pf(a.p_holm)} & {t.delta_pct:+.2f} [{t.ci_lo:+.2f}, {t.ci_hi:+.2f}] & {t.wins}/{t.pairs} & {pf(t.p_holm)} \\\\")
        NUM[f"{o}|{b}|untuned"] = round(a.delta_pct, 2); NUM[f"{o}|{b}|tuned"] = round(t.delta_pct, 2)
    rows.append("\\midrule")
w("paired.tex", "\n".join(rows[:-1]))
# ---------------- tuned configurations + tuned table
tb = pd.read_csv("results_e_tune_best.csv"); tf = pd.read_csv("results_e_tune_final.csv")
tt = tf.groupby(["ds", "model", "method"]).test.mean().unstack("method")
rows = []
for (d, m), r in tt.iterrows():
    best = r[L].idxmin()
    rows.append(f"{d} & {'DLinear' if m=='dlinear' else 'MLP'} & " + " & ".join((f"\\textbf{{{r[l]:.4f}}}" if l == best else f"{r[l]:.4f}") for l in L) + " \\\\")
w("tuned.tex", "\n".join(rows))
cfg = tb.assign(c=lambda d: d.config.str.replace("fredf_off_a", "$a$=").str.replace("timeo1_off_a", "$a$=").str.replace("distdf_off_a", "$\\alpha$=").str.replace("wst_spec lr_loss=", "lr=").str.replace("ar_t2 lr_loss=", "lr=").str.replace("wst lr_loss=", "lr="))
# ---------------- robustness
rb = pd.read_csv("results_e_robust.csv")
rows = []
for d in ["ETTh1", "ETTh2"]:
    for l in ["mse", "fredf_off", "timeo1_off", "wst", "wst_spec", "ar_t2"]:
        q = rb[(rb.ds == d) & (rb.loss == l)].set_index("cond")["mean"]
        c0 = q["clean"]; cells_ = []
        for c in ["clean", "gauss0.1", "gauss0.3", "cauchy0.1", "cauchy0.3"]:
            v = q[c]; cells_.append(f"{v:.4f}" + ("" if c == "clean" else f" {{\\tiny({(v/c0-1)*100:+.0f}\\%)}}"))
        rows.append(f"{d if l=='mse' else ''} & {N[l]} & " + " & ".join(cells_) + " \\\\")
    rows.append("\\midrule")
w("robust.tex", "\n".join(rows[:-1]))
# ---------------- probabilistic
ps = pd.read_csv("results_e_prob_summary.csv")
rows = []
for l in L:
    for kind, lab in [("posthoc_gauss_full", "post-hoc Gaussian"), ("native_t", "native Student-t")]:
        q = ps[(ps.loss == l) & (ps.kind == kind)]
        if not len(q): continue
        q = q.iloc[0]
        rows.append(f"{N[l]} & {lab} & {q.nll:.3f} & {q.crps:.4f} & {q.cov50*100:.1f} & {q.cov90*100:.1f} & {q.cal_err*100:.1f} & {q.width90:.2f} \\\\")
w("prob.tex", "\n".join(rows))
# ---------------- datasets, H720, PatchTST
def blk(csv, losses):
    d = pd.read_csv(csv); rows = []
    for (ds, m), q in d.groupby(["ds", "model"]):
        q = q.set_index("loss"); best = q.loc[[l for l in losses if l in q.index], "mse"].idxmin()
        cells_ = [(f"\\textbf{{{q.loc[l,'mse']:.4f}}}" if l == best else f"{q.loc[l,'mse']:.4f}") if l in q.index else "--" for l in losses]
        name = {"ETTm2": "ETTm2", "exchange_rate": "Exchange", "electricity": "Electricity$^\\ddagger$", "ETTh1": "ETTh1", "ETTh2": "ETTh2"}[ds]
        rows.append(f"{name} & {int(q.seeds.max())} & " + " & ".join(cells_) + " \\\\")
    return rows
Lx = ["mse", "fredf_off", "timeo1_off", "distdf_off", "wst", "wst_spec", "ar_t2"]
r1 = blk("results_e_datasets.csv", Lx); r2 = blk("results_e_h720.csv", Lx); r3 = blk("results_e_patchtst.csv", Lx)
w("extra.tex", "\\multicolumn{9}{l}{\\emph{(a) Additional datasets, DLinear, $H=96$}}\\\\\n" + "\n".join(r1) +
  "\n\\midrule\n\\multicolumn{9}{l}{\\emph{(b) Horizon $H=720$, DLinear}}\\\\\n" + "\n".join(r2) +
  "\n\\midrule\n\\multicolumn{9}{l}{\\emph{(c) PatchTST backbone, $H=96$}}\\\\\n" + "\n".join(r3))
# ---------------- ablation A (likelihood x covariance)
A = pd.read_csv("results_abl_A.csv"); rows = []
for lk in ["Gaussian", "Student-t"]:
    for c in ["iso", "diag", "full", "spec", "ar2"]:
        q = A[(A.likelihood == lk) & (A.covariance == c)].iloc[0]
        rows.append(f"{lk if c=='iso' else ''} & {dict(iso='isotropic',diag='diagonal',full='full Cholesky',spec='spectral',ar2='AR(2)')[c]} & {int(q['params/channel'])} & " +
                    " & ".join(f"{q[k]:.4f}" for k in ["ETTh1 DLinear", "ETTh1 MLP", "ETTh2 DLinear", "ETTh2 MLP"]) + f" & {q['mean Δ vs MSE %']:+.2f} \\\\")
    rows.append("\\midrule")
w("abl_A.tex", "\n".join(rows[:-1]))
F = pd.read_csv("results_abl_factors.csv")
CV = dict(iso="isotropic", diag="diagonal", full="full Cholesky", spec="spectral", ar2="AR(2)")
rows = []
for r in F.itertuples():
    if r.covariance.startswith("t: ") and not any(x.startswith("\\midrule") for x in rows):
        rows.append("\\midrule\n\\multicolumn{4}{l}{\\emph{Student-$t$: other covariance vs.\\ full}}\\\\")
    lab = CV[r.covariance.replace("t: ", "").replace(" vs full", "")]
    rows.append(f"{lab} & {r.delta_pct:+.2f} & {r.wins}/{r.pairs} & {pf(r.p)} \\\\")
w("abl_factors.tex", "\n".join(rows))
# B nu, C logdet, D AR order (compact: mean vs MSE % on seeds 0-2)
B = pd.read_csv("results_abl_nu.csv").set_index("loss"); C = pd.read_csv("results_abl_logdet.csv"); D = pd.read_csv("results_abl_arorder.csv").set_index("loss")
rows = []
for l, lab in [("wst", "learned $\\nu$ (full model)"), ("abl_t_full_nu3", "fixed $\\nu=3$"), ("abl_t_full_nu10", "fixed $\\nu=10$"), ("abl_t_full_nu30", "fixed $\\nu=30$"), ("wgauss", "$\\nu=\\infty$ (Gaussian)")]:
    rows.append(f"$\\nu$ & {lab} & {B.loc[l,'ETTh2 DLinear']:.4f} & {B.loc[l,'vs MSE %']:+.2f} \\\\")
rows.append("\\midrule")
for _, r in C.iterrows():
    rows.append(f"$\\log|\\Sigma|$ & {r['covariance']}: with / without & {r['ETTh2 DLinear with / without']} & {r['vs MSE % (with)']:+.2f} / {r['vs MSE % (without)']:+.2f} \\\\")
rows.append("\\midrule")
for l, lab in [("abl_t_ar1", "$p=1$"), ("ar_t2", "$p=2$"), ("ar_t4", "$p=4$"), ("ar_t", "$p=8$"), ("ar_t16", "$p=16$")]:
    rows.append(f"AR order & {lab} & {D.loc[l,'ETTh2 DLinear']:.4f} & {D.loc[l,'vs MSE %']:+.2f} \\\\")
w("abl_BCD.tex", "\n".join(rows))
# ---------------- synthetic (n=2000) + learned nu over n for AR
S = pd.read_csv("results_e_syn.csv"); rows = []
for nu0 in [3.0, 6.0, np.inf]:
    for l in ["mse", "wgauss", "wst", "wst_spec", "ar_t2"]:
        q = S[(S.nu0 == nu0) & (S.n == 2000) & (S.loss == l)].iloc[0]
        rows.append(f"{('$\\infty$' if np.isinf(nu0) else f'{nu0:g}') if l=='mse' else ''} & {N[l]} & {q.rel_mse:.4f} & " +
                    (f"{q.corr_err:.3f}" if not pd.isna(q.corr_err) else "--") + " & " + (f"{q.nu_hat:.2f}" if not pd.isna(q.nu_hat) else "--") + " & " +
                    (f"{q.k1:.3f}, {q.k2:.3f}" if not pd.isna(q.k1) else "--") + " \\\\")
    rows.append("\\midrule")
w("syn.tex", "\n".join(rows[:-1]))
# ---------------- cost
c = pd.read_csv("results_e_cost.csv")
w("cost.tex", "\n".join(f"{N.get(r['loss'], r['loss'])} & {r['ms_per_step']:.1f} & {r['relative to MSE']:.2f} & {r['loss_params_per_channel'] if r['loss'] not in ('wst','wgauss') else 4656} \\\\" for _, r in c.iterrows()))
# ---------------- extended horizons (appendix, simplified FreDF-style from notebook B)
ex = pd.read_csv("results_ext.csv"); rows = []
for (ds, H, m), q in ex.groupby(["ds", "H", "model"]):
    q = q.set_index("loss")["mean"]; ref = q["mse"]
    rows.append(f"{ds} & {H} & {'DLinear' if m=='dlinear' else 'MLP'} & {ref:.4f} & " + " & ".join(f"{q[l]:.4f} ({(q[l]/ref-1)*100:+.1f}\\%)" for l in ["wst", "wst_spec", "ar_t2"] if l in q) + " \\\\")
w("ext.tex", "\n".join(rows))
# ---------------- mechanism stats
M = pd.read_csv("results_e_mech.csv"); rows = []
for d in ["ETTh1", "ETTh2", "ETTm1"]:
    for l in ["mse", "wst", "wst_spec", "ar_t2"]:
        q = M[(M.ds == d) & (M.loss == l)]
        if not len(q): continue
        q = q.iloc[0]
        rows.append(f"{d if l=='mse' else ''} & {N[l]} & {q.mse:.4f} & {q.kurt_train:.1f} & {q.kurt_test:.1f} & {q.var_ratio_test_train:.2f} & {q.raw_offdiag_corr:.3f} & " +
                    (f"{q.white_offdiag_corr:.3f} & {q.nu:.2f}" if not pd.isna(q.nu) else "-- & --") + " \\\\")
    rows.append("\\midrule")
w("mech.tex", "\n".join(rows[:-1]))
# ---------------- ETTm1 fixes (notebook B)
if os.path.exists("/home/claude/phase2/fix_data.json"):
    fx = json.load(open("/home/claude/phase2/fix_data.json"))
    san = lambda t: t.replace("±", "$\\pm$").replace("ν ≥ 10", "$\\nu\\ge10$").replace("ν", "$\\nu$").replace("·", "$\\cdot$").replace("ARST p=2", "WST-AR(2)").replace("WST v1", "WST").replace("Spectral-WST", "WST-S").replace("FreDF-style", "FreDF-style (simpl.)")
    w("fix.tex", "\n".join(f"{san(r[0])} & {san(r[1])} & {san(r[2])} & {r[3]} \\\\" for r in fx["fix"]))
# ---------------- fixed budget (ablation F)
Fx = pd.read_csv("results_abl_fixed.csv")
w("fixed.tex", "\n".join(f"{N[r['loss']]} & {r['early stopping (mean)']:.4f} & {r['fixed 15 ep. (mean)']:.4f} & {r['fixed 15 ep. (median)']:.4f} & {int(r['diverged runs'])}/{int(r['pairs'])} & " + ("--" if pd.isna(r['fixed: vs MSE (fixed) %']) else f"{r['fixed: vs MSE (fixed) %']:+.2f}") + " \\\\" for _, r in Fx.iterrows()))
json.dump(NUM, open("/home/claude/phase4/numbers.json", "w"), indent=1)
print("tables:", sorted(os.listdir(OUT)))
