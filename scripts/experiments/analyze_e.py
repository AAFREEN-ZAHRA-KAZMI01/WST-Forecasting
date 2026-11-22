"""Analysis for Notebook E: writes results_e_*.csv / .md and figs/fig14-fig19. Robust to missing blocks."""
import json, glob, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs("figs", exist_ok=True)
NAME = {"mse": "MSE", "fredf_off": "FreDF", "timeo1_off": "Time-o1", "distdf_off": "DistDF", "wgauss": "WG (Gauss., full Σ)", "abl_g_ar2": "Gauss. AR(2)",
        "wst": "WST", "wst_spec": "WST-S", "ar_t2": "WST-AR(2)", "ar_t": "WST-AR(8)"}
OURS = ["wst", "wst_spec", "ar_t2"]
def load(pat): return [json.load(open(f)) for f in glob.glob(pat)]
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj
def boot_ci(d, B=5000, seed=0):
    rng = np.random.RandomState(seed); d = np.asarray(d); b = rng.choice(d, (B, len(d))).mean(1); return np.percentile(b, [2.5, 97.5])
def paired(a, b):
    d = (a / b - 1) * 100; d = d.dropna()
    p = wilcoxon(d.values).pvalue if len(d) > 5 and np.any(d != 0) else np.nan
    lo, hi = boot_ci(d.values) if len(d) > 1 else (np.nan, np.nan)
    return {"delta_pct": d.mean(), "ci_lo": lo, "ci_hi": hi, "wins": int((d < 0).sum()), "pairs": len(d), "p": p}
OUT = {}
# ------------------------------------------------ B4 synthetic
try:
    S = pd.DataFrame(load("results_e/syn/*.json"))
    if len(S):
        S["rel_mse"] = S.test_mse / S.oracle_mse
        S["k1"] = S.kappa.map(lambda k: k[0] if isinstance(k, list) else np.nan); S["k2"] = S.kappa.map(lambda k: k[1] if isinstance(k, list) else np.nan)
        g = S.groupby(["nu0", "n", "loss"]).agg(rel_mse=("rel_mse", "mean"), corr_err=("corr_rel_err", "mean"), sigma_err=("sigma_rel_err", "mean"),
                                                nu_hat=("nu_hat", "mean"), nu_sd=("nu_hat", "std"), k1=("k1", "mean"), k2=("k2", "mean"), seeds=("seed", "count")).reset_index()
        g.to_csv("results_e_syn.csv", index=False); OUT["syn"] = g
        fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
        for l, c in [("wst", "#e8590c"), ("wst_spec", "#1c7ed6"), ("ar_t2", "#2f9e44")]:
            q = g[g.loss == l]
            for nu0, mk in [(3.0, "o"), (6.0, "s")]:
                qq = q[q.nu0 == nu0]; ax[0].errorbar(qq.n * (1 + 0.04 * ["wst", "wst_spec", "ar_t2"].index(l)), qq.nu_hat, yerr=qq.nu_sd, marker=mk, color=c, ls="-", label=f"{NAME[l]}, true ν={nu0:g}")
        ax[0].axhline(3, color="k", ls=":", lw=.8); ax[0].axhline(6, color="k", ls="--", lw=.8); ax[0].set_xscale("log"); ax[0].set_xlabel("training windows n"); ax[0].set_ylabel("learned ν")
        ax[0].set_title("(a) Recovered degrees of freedom (dotted: ν=3, dashed: ν=6)", fontsize=9.5); ax[0].legend(fontsize=6.5, frameon=False, ncol=2)
        for l, c, ls in [("ar_t2", "#2f9e44", "-"), ("abl_g_ar2", "#2f9e44", ":"), ("wst", "#e8590c", "-"), ("wgauss", "#e8590c", ":"), ("wst_spec", "#1c7ed6", "-")]:
            q = g[(g.loss == l) & (g.nu0 == 3.0)]; ax[1].plot(q.n, q.corr_err, marker="o", color=c, ls=ls, label=NAME[l])
        ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("training windows n"); ax[1].set_ylabel("‖corr(Σ̂) − corr(Σ₀)‖ / ‖corr(Σ₀)‖")
        ax[1].set_title("(b) Covariance recovery, true ν = 3 (solid: Student-t, dotted: Gaussian)", fontsize=9.5); ax[1].legend(fontsize=7, frameon=False)
        for i, l in enumerate(["mse", "wgauss", "abl_g_ar2", "wst", "wst_spec", "ar_t2"]):
            q = g[(g.loss == l) & (g.n == 2000)].sort_values("nu0")
            ax[2].bar(np.arange(3) + (i - 2.5) * 0.13, q.rel_mse, 0.13, label=NAME[l], color=["#495057", "#adb5bd", "#ced4da", "#e8590c", "#1c7ed6", "#2f9e44"][i])
        ax[2].set_xticks(range(3)); ax[2].set_xticklabels(["ν₀ = 3", "ν₀ = 6", "Gaussian"]); ax[2].set_ylim(0.98, None); ax[2].axhline(1, color="k", lw=.7)
        ax[2].set_ylabel("test MSE / oracle MSE"); ax[2].set_title("(c) Forecast accuracy relative to the oracle (n = 2000)", fontsize=9.5); ax[2].legend(fontsize=7, frameon=False, ncol=2)
        for a in ax: a.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.savefig("figs/fig14_synthetic_recovery.png", dpi=170); plt.close()
except Exception as _e:
    print('analysis block skipped (not enough runs in this session):', repr(_e)[:200])
# ------------------------------------------------ B5 probabilistic
try:
    P = load("results_e/P/*.json")
    if P:
        rows = []
        for r in P:
            for kind, sc in r["prob"].items():
                rows.append({"ds": r["ds"], "model": r["model"], "loss": r["loss"], "seed": r["seed"], "kind": kind, "mse": r["test_mse"], **sc})
        D = pd.DataFrame(rows); D.to_csv("results_e_prob_all.csv", index=False)
        summ = D.groupby(["loss", "kind"]).agg(nll=("nll", "mean"), crps=("crps", "mean"), cal_err=("cal_err", "mean"), cov50=("cov50", "mean"), cov90=("cov90", "mean"),
                                               width90=("width90", "mean"), n=("seed", "count")).reset_index()
        summ["method"] = summ.loss.map(NAME); summ.to_csv("results_e_prob_summary.csv", index=False); OUT["prob"] = summ
        # paired: our native t vs best post-hoc Gaussian of each baseline (same ds/model/seed)
        piv = {k: D[D.kind == k].pivot_table(index=["ds", "model", "seed"], columns="loss", values=["nll", "crps", "cal_err"]) for k in D.kind.unique()}
        pr = []
        for o in OURS:
            for b in ["mse", "fredf_off", "timeo1_off", "distdf_off"]:
                for met in ["nll", "crps"]:
                    a = piv["native_t"][met][o]; bb = piv["posthoc_gauss_full"][met][b]
                    dd = (a - bb).dropna()
                    pr.append({"ours (native t)": NAME[o], "baseline (post-hoc full Gaussian)": NAME[b], "metric": met, "mean diff": dd.mean(), "ours better": int((dd < 0).sum()), "pairs": len(dd),
                               "p": wilcoxon(dd.values).pvalue if len(dd) > 5 else np.nan})
        PR = pd.DataFrame(pr); PR["p_holm"] = holm(PR.p.fillna(1)); PR.to_csv("results_e_prob_paired.csv", index=False); OUT["prob_paired"] = PR
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
        order = ["mse", "fredf_off", "timeo1_off", "distdf_off", "wst", "wst_spec", "ar_t2"]
        for k, (kind, col, lab) in enumerate([("posthoc_gauss_full", "#adb5bd", "post-hoc Gaussian (val. covariance)"), ("native_t", "#e8590c", "native learned Student-t (ours)")]):
            q = summ[summ.kind == kind].set_index("loss").reindex(order)
            ax[0].bar(np.arange(7) + (k - .5) * .38, q.crps, .38, color=col, label=lab); ax[1].bar(np.arange(7) + (k - .5) * .38, q.cal_err * 100, .38, color=col, label=lab)
        for a, t in zip(ax, ["mean CRPS (lower = better)", "calibration error, mean |coverage − nominal| (%)"]):
            a.set_xticks(range(7)); a.set_xticklabels([NAME[o] for o in order], rotation=20, fontsize=8); a.set_title(t, fontsize=10); a.spines[["top", "right"]].set_visible(False)
        lo = summ.crps.min(); ax[0].set_ylim(lo * 0.97, summ.crps.max() * 1.04); ax[0].legend(fontsize=8, frameon=False, loc="upper left")
        plt.tight_layout(); plt.savefig("figs/fig15_probabilistic.png", dpi=170); plt.close()
except Exception as _e:
    print('analysis block skipped (not enough runs in this session):', repr(_e)[:200])
# ------------------------------------------------ B6 robustness
try:
    R = pd.DataFrame([{"ds": r["ds"], "loss": r["loss"], "seed": r["seed"], "cond": r["tag"], "mse": r["test_mse"]} for r in load("results_e/R/*.json")])
    if len(R):
        base = pd.DataFrame([{"ds": r["dataset"], "loss": r["dataset_model_loss"][1], "seed": r["seed"], "cond": {"clean": "clean", "contam": "gauss0.1"}[r["setting"]], "mse": r["test_mse"]}
                             for r in load("results_cmp/*_dlinear_*.json") if r["seed"] < 3 and r["dataset_model_loss"][1] in ["mse", "fredf_off", "timeo1_off", "wst", "wst_spec", "ar_t2"]])
        R = pd.concat([base, R]); conds = [c for c in ["clean", "gauss0.1", "gauss0.2", "gauss0.3", "cauchy0.1", "cauchy0.2", "cauchy0.3"] if c in set(R.cond)]
        T = R.groupby(["ds", "cond", "loss"]).mse.agg(["mean", "std", "count"]).reset_index(); T.to_csv("results_e_robust.csv", index=False)
        W = T.pivot_table(index=["ds", "loss"], columns="cond", values="mean")[conds].round(4); OUT["robust"] = W
        pv = R.pivot_table(index=["ds", "cond", "seed"], columns="loss", values="mse")
        rr = []
        for c in conds:
            q = pv.xs(c, level="cond")
            for o in OURS:
                for b in ["mse", "fredf_off", "timeo1_off"]: rr.append({"condition": c, "ours": NAME[o], "vs": NAME[b], **paired(q[o], q[b])})
        RR = pd.DataFrame(rr); RR["p_holm"] = holm(RR.p.fillna(1)); RR.to_csv("results_e_robust_paired.csv", index=False); OUT["robust_paired"] = RR
        fig, ax = plt.subplots(2, 2, figsize=(12, 6.4), sharex="col")
        cols = {"mse": "#495057", "fredf_off": "#9aa5b1", "timeo1_off": "#6b7b8c", "wst": "#e8590c", "wst_spec": "#1c7ed6", "ar_t2": "#2f9e44"}
        for i, ds in enumerate(["ETTh1", "ETTh2"]):
            for j, (kind, xs) in enumerate([("gauss", ["clean", "gauss0.1", "gauss0.3"]), ("cauchy", ["clean", "cauchy0.1", "cauchy0.3"])]):
                for l, c in cols.items():
                    v = [W.loc[(ds, l), x] if ((ds, l) in W.index and x in W.columns) else np.nan for x in xs]
                    ax[i, j].plot([0, 10, 30], v, "o-", color=c, label=NAME[l], lw=2 if l in OURS else 1.3)
                ax[i, j].set_title(f"{ds}: {'Gaussian N(0,3²)' if kind=='gauss' else 'Cauchy (ν=1)'} label noise", fontsize=10); ax[i, j].set_ylabel("test MSE (clean test set)")
                ax[i, j].spines[["top", "right"]].set_visible(False)
                if kind == "cauchy": ax[i, j].set_yscale("log")
        for a in ax[1]: a.set_xlabel("% of training windows contaminated")
        ax[0, 0].legend(fontsize=8, frameon=False, ncol=2); plt.tight_layout(); plt.savefig("figs/fig16_robustness.png", dpi=170); plt.close()
except Exception as _e:
    print('analysis block skipped (not enough runs in this session):', repr(_e)[:200])
# ------------------------------------------------ B7 fair tuning
try:
    T1, T2 = load("results_e/T1/*.json"), load("results_e/T2/*.json")
    if T1:
        meth = lambda l: l.split("_a")[0] if l.startswith(("fredf_off", "timeo1_off", "distdf_off")) else l
        t1 = pd.DataFrame([{"ds": r["ds"], "model": r["model"], "method": meth(r["loss"]), "config": r["loss"] + ("" if r["loss"].startswith(("fredf", "timeo1", "distdf")) else f" lr_loss={r['kw']['lr_loss']}"),
                            "loss": r["loss"], "tag": r["tag"], "val": r["best_val_mse"], "test": r["test_mse"], "seed": 0} for r in T1])
        t1.to_csv("results_e_tune_grid.csv", index=False)
        best = t1.loc[t1.groupby(["ds", "model", "method"]).val.idxmin()]
        best.to_csv("results_e_tune_best.csv", index=False); OUT["tune_best"] = best
        if T2:
            t2 = pd.DataFrame([{"ds": r["ds"], "model": r["model"], "method": meth(r["loss"]), "loss": r["loss"], "tag": r["tag"], "test": r["test_mse"], "seed": r["seed"]} for r in T2])
            fin = pd.concat([best[["ds", "model", "method", "loss", "tag", "test", "seed"]], t2])
            mse = pd.DataFrame([{"ds": r["dataset"], "model": r["dataset_model_loss"][0], "method": "mse", "loss": "mse", "tag": "", "test": r["test_mse"], "seed": r["seed"]}
                                for r in load("results_cmp/*_clean_*_mse_s*.json") if r["seed"] < 3])
            fin = pd.concat([fin, mse]); fin.to_csv("results_e_tune_final.csv", index=False)
            pv = fin.pivot_table(index=["ds", "model", "seed"], columns="method", values="test")
            tab = fin.groupby(["ds", "model", "method"]).test.mean().unstack("method").round(4); OUT["tune_table"] = tab
            tp = [{"ours (tuned)": NAME[o], "vs (tuned)": NAME[b], **paired(pv[o], pv[b])} for o in OURS for b in ["mse", "fredf_off", "timeo1_off", "distdf_off"] if o in pv and b in pv]
            TP = pd.DataFrame(tp); TP["p_holm"] = holm(TP.p.fillna(1)); TP.to_csv("results_e_tune_paired.csv", index=False); OUT["tune_paired"] = TP
except Exception as _e:
    print('analysis block skipped (not enough runs in this session):', repr(_e)[:200])
# ------------------------------------------------ B8 mechanism
try:
    M = load("results_e/M/*.json") + [r for r in P if r["model"] == "dlinear"]
    if M:
        mm = pd.DataFrame([{"ds": r["ds"], "loss": r["loss"], "seed": r["seed"], "mse": r["test_mse"], "nu": (r["hist"]["nu"][-1] if r["hist"].get("nu") and r["hist"]["nu"][-1] is not None else np.nan),
                            **{k: v for k, v in r.get("mech", {}).items() if not isinstance(v, list) and v is not None}} for r in M if r.get("mech")])
        ms = mm.groupby(["ds", "loss"]).mean(numeric_only=True).drop(columns="seed").round(4); ms.to_csv("results_e_mech.csv"); OUT["mech"] = ms
        hl = [r for r in load("results_e/M/*.json") if r["tag"] == "hld"]
        fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
        for r in hl:
            cov = {"wst": "full", "abl_t_full_nold": "full", "wst_spec": "spectral", "abl_t_spec_nold": "spectral", "ar_t2": "AR(2)", "abl_t_ar2_nold": "AR(2)"}[r["loss"]]
            c = {"full": "#e8590c", "spectral": "#1c7ed6", "AR(2)": "#2f9e44"}[cov]
            ax[0].plot(np.arange(1, len(r["hist"]["hld"]) + 1), np.asarray(r["hist"]["hld"]) * 2, color=c, ls="-" if "nold" not in r["loss"] else "--", label=f"{cov} {'without' if 'nold' in r['loss'] else 'with'} log|Σ|")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("log|Σ| / H  (mean over channels)"); ax[0].set_title("(a) Scale of the learned Σ, ETTh2 DLinear", fontsize=10); ax[0].legend(fontsize=7, frameon=False)
        r_w = next((r for r in P if r["ds"] == "ETTh1" and r["model"] == "dlinear" and r["loss"] == "wst" and r["seed"] == 0), None)
        r_m = next((r for r in P if r["ds"] == "ETTh1" and r["model"] == "dlinear" and r["loss"] == "mse" and r["seed"] == 0), None)
        if r_w and r_m:
            A = np.asarray(r_m["resid_corr"]); Bm = np.asarray(r_w["mech"]["sigma_corr"]); Z = np.tril(A) + np.triu(Bm, 1)
            im = ax[1].imshow(Z, cmap="RdBu_r", vmin=-1, vmax=1); plt.colorbar(im, ax=ax[1], fraction=0.04)
            ax[1].set_title("(b) ETTh1: residual correlation of MSE model (lower)\nvs correlation of learned Σ, channel 1 (upper)", fontsize=9); ax[1].set_xlabel("horizon step"); ax[1].set_ylabel("horizon step")
        ka = {r["ds"]: np.asarray(r["kappa"]) for r in load("results_e/M/*.json") if r["loss"] == "ar_t" and r.get("kappa") is not None}
        for k, (ds, kap) in enumerate(sorted(ka.items())):
            ax[2].bar(np.arange(1, 9) + (k - 1) * 0.27, kap.mean(0), 0.27, label=ds)
        ax[2].axhline(0, color="k", lw=.7); ax[2].set_xlabel("lag j"); ax[2].set_ylabel("learned partial autocorrelation κ_j (mean over channels)"); ax[2].set_title("(c) Learned PACF of the error process, WST-AR(8)", fontsize=10); ax[2].legend(fontsize=8, frameon=False)
        for a in (ax[0], ax[2]): a.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.savefig("figs/fig17_mechanism.png", dpi=170); plt.close()
except Exception as _e:
    print('analysis block skipped (not enough runs in this session):', repr(_e)[:200])
# ------------------------------------------------ C10/C11/C12 datasets, H720, PatchTST
try:
    def simple(pat, key="ds"):
        rr = load(pat)
        if not rr: return None
        d = pd.DataFrame([{"ds": r.get("ds"), "model": r.get("model"), "loss": r.get("loss"), "seed": r["seed"], "mse": r["test_mse"], "mae": r["test_mae"], "epochs": r["epochs_run"]} for r in rr])
        t = d.groupby(["ds", "model", "loss"]).agg(mse=("mse", "mean"), sd=("mse", "std"), mae=("mae", "mean"), seeds=("seed", "count"), epochs=("epochs", "mean")).reset_index()
        ref = t[t.loss == "mse"].set_index(["ds", "model"]).mse
        t["vs MSE %"] = [(row.mse / ref.get((row.ds, row.model), np.nan) - 1) * 100 for row in t.itertuples()]
        pv = d.pivot_table(index=["ds", "model", "seed"], columns="loss", values="mse")
        pr = [{"ours": NAME[o], "vs": NAME[b], **paired(pv[o], pv[b])} for o in OURS if o in pv for b in ["mse", "fredf_off", "timeo1_off", "distdf_off"] if b in pv]
        return t, pd.DataFrame(pr)
    for blk, pat in [("datasets", "results_e/D/*.json"), ("h720", "results_e/H720/*.json"), ("patchtst", "results_e/PT/*.json")]:
        res = simple(pat)
        if res: res[0].to_csv(f"results_e_{blk}.csv", index=False); res[1].to_csv(f"results_e_{blk}_paired.csv", index=False); OUT[blk] = res
except Exception as _e:
    print('analysis block skipped (not enough runs in this session):', repr(_e)[:200])
# ------------------------------------------------ B9 statistics over the main comparisons (Notebook C) + cost
try:
    cmp = pd.read_csv("results_cmp_paired.csv") if os.path.exists("results_cmp_paired.csv") else None
    if cmp is not None:
        R0 = [json.load(open(f)) for f in glob.glob("results_cmp/*.json")]
        df = pd.DataFrame([{"ds": r["dataset"], "set": r["setting"], "model": r["dataset_model_loss"][0], "loss": r["dataset_model_loss"][1], "seed": r["seed"], "mse": r["test_mse"]} for r in R0])
        pv = df.pivot_table(index=["ds", "set", "model", "seed"], columns="loss", values="mse")
        st = [{"ours": NAME[o], "vs": NAME[b], **paired(pv[o], pv[b])} for o in OURS for b in ["mse", "fredf_off", "timeo1_off", "distdf_off"] if o in pv and b in pv]
        ST = pd.DataFrame(st); ST["p_holm"] = holm(ST.p.fillna(1)); ST.to_csv("results_e_stats_main.csv", index=False); OUT["stats"] = ST
    if os.path.exists("results_e/cost.json"):
        c = pd.DataFrame(json.load(open("results_e/cost.json"))); c["relative to MSE"] = (c.ms_per_step / c.ms_per_step.iloc[0]).round(2); c.to_csv("results_e_cost.csv", index=False); OUT["cost"] = c
    for k, v in OUT.items():
        print(f"\n===== {k}"); [print(x.round(4).to_string()) for x in (v if isinstance(v, tuple) else (v,))]
except Exception as _e:
    print('analysis block skipped (not enough runs in this session):', repr(_e)[:200])
