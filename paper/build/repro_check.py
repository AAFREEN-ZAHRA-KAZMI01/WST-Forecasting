"""Re-run a stratified sample of stored runs with the current code in a fresh process and compare test MSE."""
import os, sys, json, glob
H = int(os.environ.get("ETT_H", "96"))
import ettlib as E, e_lib as X
jobs = {
 96: [("results_cmp/ETTh2_contam_mlp_timeo1_off_s3.json", dict(ds="ETTh2", m="mlp", l="timeo1_off", s=3, kw=dict(contam_p=0.1))),
      ("results_cmp/ETTh1_clean_mlp_distdf_off_s4.json", dict(ds="ETTh1", m="mlp", l="distdf_off", s=4, kw={})),
      ("results_cmp/ETTh2_clean_dlinear_wst_spec_s2.json", dict(ds="ETTh2", m="dlinear", l="wst_spec", s=2, kw={})),
      ("results_abl/ETTh2_clean_mlp_abl_g_spec_s1.json", dict(ds="ETTh2", m="mlp", l="abl_g_spec", s=1, kw={})),
      ("results_abl/ETTh1_fixed_dlinear_wst_s2.json", dict(ds="ETTh1", m="dlinear", l="wst", s=2, kw=dict(select="last"))),
      ("results_abl/ETTh2_clean_dlinear_abl_t_full_nu3_s0.json", dict(ds="ETTh2", m="dlinear", l="abl_t_full_nu3", s=0, kw={})),
      ("results_e/R/ETTh2_dlinear_mse_cauchy0.3_s1.json", dict(ds="ETTh2", m="dlinear", l="mse", s=1, kw=dict(contam_p=0.3, contam_amp=1.0, contam_kind="cauchy"))),
      ("results_e/R/ETTh1_dlinear_ar_t2_cauchy0.3_s2.json", dict(ds="ETTh1", m="dlinear", l="ar_t2", s=2, kw=dict(contam_p=0.3, contam_amp=1.0, contam_kind="cauchy"))),
      ("results_e/D/ETTm2_dlinear_wst_spec__s1.json", dict(ds="ETTm2", m="dlinear", l="wst_spec", s=1, kw={})),
      ("results_e/D/exchange_rate_dlinear_wst__s0.json", dict(ds="exchange_rate", m="dlinear", l="wst", s=0, kw={})),
      ("results_e/PT/ETTh1_patchtst_ar_t2__s0.json", dict(ds="ETTh1", m="patchtst", l="ar_t2", s=0, kw={}))],
 720: [("results_e/H720/ETTh2_dlinear_wst_spec_s0.json", dict(ds="ETTh2", m="dlinear", l="wst_spec", s=0, kw={}))],
}
# tuned run: find its config
for f in sorted(glob.glob("results_e/T2/ETTh2_mlp_wst_spec_*_s1.json"))[:1]:
    r = json.load(open(f)); jobs[96].append((f, dict(ds="ETTh2", m="mlp", l=r["loss"], s=1, kw=r["kw"])))
out = []
for f, j in jobs.get(H, []):
    old = json.load(open(f))["test_mse"]
    new = E.run(E.load_data(j["ds"]), j["m"], j["l"], j["s"], **j["kw"])["test_mse"]
    out.append({"file": f, "stored": old, "rerun": new, "abs_diff": abs(old - new)}); print(out[-1], flush=True)
json.dump(out, open(f"/home/claude/phase4/repro_H{H}.json", "w"), indent=1)
