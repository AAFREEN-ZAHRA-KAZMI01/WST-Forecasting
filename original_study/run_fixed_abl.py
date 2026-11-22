"""Fixed-budget control for the covariance ablation variants (15 epochs, final-epoch model)."""
import json, os, sys, time
import ettlib as E
ds = sys.argv[1]
data = E.load_ett(ds)
t0 = time.time()
for model in ["dlinear", "mlp"]:
    for loss in ["wst_diag", "wst_iso"]:
        for seed in range(3):
            fn = f"results/{ds}_fixed_{model}_{loss}_s{seed}.json"
            if os.path.exists(fn):
                continue
            res = E.run(data, model, loss, seed, patience=10**6, select="last")
            res.update({"dataset": ds, "setting": "fixed", "model": model, "loss": loss})
            json.dump(res, open(fn, "w"))
            print(f"[{time.time()-t0:5.0f}s] {ds} {model} {loss} s{seed}: test_mse {res['test_mse']:.4f}", flush=True)
print("DONE", ds)
