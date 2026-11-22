"""Ablation grid for the WST family. usage: python run_abl.py ETTh1|ETTh2   (resumable)"""
import sys, json, os, ettlib as E
ds = sys.argv[1]; data = E.load_ett(ds)
S5, S3 = [0, 1, 2, 3, 4], [0, 1, 2]
BLOCKS = [  # (setting, contamination, select, losses, seeds)
    ("clean", 0.0, "val", ["mse", "abl_g_iso", "abl_g_diag", "wgauss", "abl_g_spec", "abl_g_ar2", "wst_iso", "wst_diag", "wst", "wst_spec", "ar_t2"], S5),  # A: likelihood x covariance
    ("clean", 0.0, "val", ["abl_t_full_nu3", "abl_t_full_nu10", "abl_t_full_nu30"], S3),                                                               # B: degrees of freedom
    ("clean", 0.0, "val", ["abl_t_full_nold", "abl_t_ar2_nold", "abl_t_spec_nold"], S3),                                                               # C: log-det term
    ("clean", 0.0, "val", ["abl_t_ar1", "ar_t4", "ar_t", "ar_t16"], S3),                                                                               # D: AR order
    ("contam", 0.1, "val", ["mse", "wgauss", "wst_iso", "wst", "abl_g_spec", "wst_spec", "abl_g_ar2", "ar_t2"], S5),                                    # E: robustness
    ("fixed", 0.0, "last", ["mse", "wgauss", "wst", "wst_spec", "ar_t2"], S3),                                                                         # F: fixed training budget
]
for setting, cp, sel, losses, seeds in BLOCKS:
    for m in ["dlinear", "mlp"]:
        for l in losses:
            for s in seeds:
                f = f"results_abl/{ds}_{setting}_{m}_{l}_s{s}.json"
                if os.path.exists(f): continue
                r = E.run(data, m, l, s, contam_p=cp, select=sel); r["setting"] = setting; r["dataset"] = ds
                json.dump(r, open(f, "w")); print(ds, setting, m, l, s, round(r["test_mse"], 4), flush=True)
