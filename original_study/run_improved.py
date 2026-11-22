"""Improvement experiments. Usage: python run_improved.py ETTh1
Each run trains for the full budget and logs validation AND test MSE after every epoch, so both the
early-stopping rule (patience 3, as in the main protocol) and the last-epoch rule can be evaluated afterwards."""
import json, os, sys, time
import numpy as np
import ettlib as E

ds = sys.argv[1]
SEEDS = [0, 1, 2]
# variant name -> (loss function, epochs, cosine schedule)
VARIANTS = {
    "wst_spec":   ("wst_spec",   15, False),   # idea 1: spectral (circulant) covariance
    "wst_spec_s": ("wst_spec_s", 15, False),   # idea 1 + 4: + smoothness prior on the spectrum
    "wst_reg":    ("wst_reg",    15, False),   # idea 4: regularised full covariance
    "wgauss_reg": ("wgauss_reg", 15, False),   # idea 4 applied to the Gaussian variant
    "wst_sched":  ("wst",        30, True),    # idea 3: original WST, 30 epochs + cosine decay
    "wst_all":    ("wst_spec_s", 30, True),    # ideas 1 + 3 + 4 combined
    "wst_base":   ("wst",        15, False),   # original WST re-run with per-epoch test logging (reference)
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
