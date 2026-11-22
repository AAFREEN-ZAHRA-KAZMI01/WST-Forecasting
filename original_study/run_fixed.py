"""Fixed-budget control: every loss trained exactly 15 epochs, no early stopping, final-epoch model evaluated."""
import json, os, sys, time
import ettlib as E
ds = sys.argv[1]
data = E.load_ett(ds)
t0 = time.time()
for model in ["dlinear", "mlp"]:
    for loss in ["mse", "fredf", "timeo1", "distdf", "wgauss", "wst"]:
        for seed in range(3):
            fn = f"results/{ds}_fixed_{model}_{loss}_s{seed}.json"
            if os.path.exists(fn):
                continue
            res = E.run(data, model, loss, seed, patience=10**6, select="last")
            res.update({"dataset": ds, "setting": "fixed", "model": model, "loss": loss})
            json.dump(res, open(fn, "w"))
            print(f"[{time.time()-t0:5.0f}s] {ds} {model} {loss} s{seed}: test_mse {res['test_mse']:.4f} ep {res['epochs_run']}", flush=True)
print("DONE", ds)
