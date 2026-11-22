"""Extended validation: other horizons / dataset. Usage: ETT_H=192 python run_ext.py ETTh1 [dlinear,mlp]   (clean training, patience-3 early stopping)"""
import json, os, sys, time
import numpy as np
import ettlib as E
ds = sys.argv[1]; models = (sys.argv[2] if len(sys.argv) > 2 else "dlinear,mlp").split(",")
H = E.H_OUT; SEEDS = [0, 1, 2]
LOSSES = ["mse", "fredf", "ar_t2", "wst_spec", "wst"]
os.makedirs("results_ext", exist_ok=True)
data = E.load_ett(ds); t0 = time.time()
for model in models:
    for seed in SEEDS:
        for loss in LOSSES:
            fn = f"results_ext/{ds}_H{H}_{model}_{loss}_s{seed}.json"
            if os.path.exists(fn): continue
            res = E.run(data, model, loss, seed)
            res.update(dataset=ds, horizon=H, model=model, loss=loss)
            json.dump(res, open(fn, "w"))
            print(f"[{time.time()-t0:5.0f}s] {ds} H{H} {model} {loss} s{seed}: test_mse {res['test_mse']:.4f} mae {res['test_mae']:.4f} ep {res['epochs_run']} ({res['time_s']:.0f}s)", flush=True)
print("DONE", ds, H)
