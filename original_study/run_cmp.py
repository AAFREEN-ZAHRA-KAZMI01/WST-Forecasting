"""Official-faithful baselines (FreDF/Time-o1/DistDF ports) vs MSE vs ours. usage: python run_cmp.py ETTh1|ETTh2"""
import sys, json, os, ettlib as E
ds = sys.argv[1]; data = E.load_ett(ds)
LOSSES = ["mse", "fredf_off", "timeo1_off", "distdf_off", "wst", "wst_spec", "ar_t2"]
for setting, cp in [("clean", 0.0), ("contam", 0.1)]:
    for m in ["dlinear", "mlp"]:
        for l in LOSSES:
            for s in range(5):
                f = f"results_cmp/{ds}_{setting}_{m}_{l}_s{s}.json"
                if os.path.exists(f): continue
                r = E.run(data, m, l, s, contam_p=cp); r["setting"] = setting; r["dataset"] = ds
                json.dump(r, open(f, "w"))
                print(ds, setting, m, l, s, round(r["test_mse"], 4), flush=True)
