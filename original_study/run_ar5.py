"""Improvement experiments. Usage: python run_improved.py ETTh1
Each run trains for the full budget and logs validation AND test MSE after every epoch, so both the
early-stopping rule (patience 3, as in the main protocol) and the last-epoch rule can be evaluated afterwards."""
import json, os, sys, time
import numpy as np
import ettlib as E

ds = sys.argv[1]
SEEDS = [3, 4]
# variant name -> (loss function, epochs, cosine schedule)
VARIANTS = {
    "wst_base":   ("wst",      15, False),
    "wst_spec":   ("wst_spec", 15, False),
    "ar_t":       ("ar_t",     15, False),
    "ar_t2":      ("ar_t2",    15, False),
}
os.makedirs("results_imp", exist_ok=True)
data = E.load_ett(ds)
t0 = time.time()
for tag, p in [("clean", 0.0), ("contam", 0.10)]:
    for model in ["dlinear", "mlp"]:
        for var, (loss, ep, cos) in VARIANTS.items():
            for seed in SEEDS:
                fn = f"results_imp/{ds}_{tag}_{model}_{var}_s{seed}.json"
                if os.path.exists(fn):
                    continue
                res = E.run(data, model, loss, seed, contam_p=p, epochs=ep, patience=10**6, cosine=cos, track_test=True)
                res.update({"dataset": ds, "setting": tag, "model": model, "variant": var})
                json.dump(res, open(fn, "w"))
                print(f"[{time.time()-t0:5.0f}s] {ds} {tag} {model} {var} s{seed}: last-epoch test {res['hist']['test_mse'][-1]:.4f} "
                      f"(best-val-epoch test {res['test_mse']:.4f}) ({res['time_s']:.0f}s)", flush=True)
print("DONE", ds)
