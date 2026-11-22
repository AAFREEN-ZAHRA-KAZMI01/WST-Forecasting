"""Qualitative examples: forecasts of MSE / FreDF / WST-AR(2) on ETTh2 test windows, clean and 30 % Cauchy-contaminated training."""
import json, numpy as np, ettlib as E, e_lib as X
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = E.load_data("ETTh2"); xte, yte = d["test"]
runs = {}
for tag, kw in [("clean", {}), ("cauchy", dict(contam_p=0.3, contam_amp=1.0, contam_kind="cauchy"))]:
    for l in ["mse", "fredf_off", "ar_t2"]:
        r, a = E.run(d, "dlinear", l, 0, return_artifacts=True, **kw)
        runs[(tag, l)] = (r, a); print(tag, l, round(r["test_mse"], 4), flush=True)
r, a = runs[("clean", "ar_t2")]; S = X.sigma_from_lp(a["lp"], "ar2", 96); nu = r["hist"]["nu"][-1]
from scipy.stats import t as st
c = 6; q = st.ppf(0.95, nu)                                   # channel 6 = OT (oil temperature), 90 % interval
wins = [700, 1900]
fig, ax = plt.subplots(2, 2, figsize=(12, 5.6), sharex=True)
col = {"mse": "#495057", "fredf_off": "#74c0fc", "ar_t2": "#e8590c"}; lab = {"mse": "MSE", "fredf_off": "FreDF (official loss)", "ar_t2": "WST-AR(2) (ours)"}
for i, tag in enumerate(["clean", "cauchy"]):
    for j, w in enumerate(wins):
        a_ = ax[i, j]; tx = np.arange(-96, 0); th = np.arange(96)
        a_.plot(tx, xte[w, c], color="k", lw=1); a_.plot(th, yte[w, c], color="k", lw=1.6, label="ground truth")
        for l in ["mse", "fredf_off", "ar_t2"]:
            p = runs[(tag, l)][1]["pred"][w, c]; a_.plot(th, p, color=col[l], lw=1.6, label=f"{lab[l]} (MSE {np.mean((p-yte[w,c])**2):.3f})")
        if tag == "clean":
            p = runs[(tag, "ar_t2")][1]["pred"][w, c]; s = np.sqrt(np.diag(S[c]))
            a_.fill_between(th, p - q * s, p + q * s, color="#e8590c", alpha=0.15, label="90 % interval, WST-AR(2)")
        a_.axvline(0, color="grey", lw=.6, ls=":"); a_.spines[["top", "right"]].set_visible(False)
        a_.set_title(f"{'Clean training' if tag=='clean' else '30 % Cauchy-contaminated training'} — test window {w}", fontsize=10)
        a_.legend(fontsize=7, frameon=False, loc="best")
for a_ in ax[1]: a_.set_xlabel("time step (0 = forecast origin)")
for a_ in ax[:, 0]: a_.set_ylabel("OT (standardised)")
plt.tight_layout(); plt.savefig("/home/claude/phase4/paper/figs/fig_qualitative.pdf"); plt.savefig("/home/claude/phase4/paper/figs/fig_qualitative.png", dpi=200)
json.dump({f"{k[0]}_{k[1]}": v[0]["test_mse"] for k, v in runs.items()}, open("/home/claude/phase4/qual_mse.json", "w"), indent=1)
