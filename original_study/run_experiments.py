"""Usage: python run_experiments.py ETTh1   (runs clean + contaminated-label experiments; resumable)"""
import json, os, sys, time
import numpy as np
import ettlib as E

ds = sys.argv[1]
SEEDS = [0, 1, 2, 3, 4]
MODELS = ["dlinear", "mlp"]
LOSSES = ["mse", "fredf", "timeo1", "distdf", "wgauss", "wst"]
SETTINGS = [("clean", 0.0), ("contam", 0.10)]
data = E.load_ett(ds)
os.makedirs("results", exist_ok=True); os.makedirs("artifacts", exist_ok=True)
t00 = time.time()
for tag, p in SETTINGS:
    for model in MODELS:
        for loss in LOSSES:
            for seed in SEEDS:
                fn = f"results/{ds}_{tag}_{model}_{loss}_s{seed}.json"
                if os.path.exists(fn):
                    continue
                art = (tag == "clean" and model == "dlinear" and seed == 0)
                out = E.run(data, model, loss, seed, contam_p=p, return_artifacts=art)
                res, a = out if art else (out, None)
                res.update({"dataset": ds, "setting": tag, "model": model, "loss": loss})
                json.dump(res, open(fn, "w"))
                if a is not None:
                    np.savez_compressed(f"artifacts/{ds}_{tag}_{model}_{loss}_s{seed}.npz", **a)
                print(f"[{time.time()-t00:6.0f}s] {ds} {tag} {model} {loss} s{seed}: test_mse {res['test_mse']:.4f} "
                      f"mae {res['test_mae']:.4f} ep {res['epochs_run']} ({res['time_s']:.0f}s)", flush=True)
print("DONE", ds)
