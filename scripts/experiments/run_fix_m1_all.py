"""ETTm1 H96 DLinear: can the degradation of WST/ARST be fixed? Usage: python run_fix_m1_all.py <part 0|1>   (QUICK=1 -> seed 0 only)"""
import json, os, sys, time
import ettlib as E
part = int(sys.argv[1])
# (tag, loss, lr, warmup)
CFG = [("lr3e-4", l, 3e-4, 0) for l in ["mse", "fredf", "wst", "wst_spec", "ar_t2"]] + \
      [("warm500", l, 1e-3, 500) for l in ["wst", "ar_t2", "wst_spec"]] + \
      [("warm500_lr3e-4", l, 3e-4, 500) for l in ["wst", "ar_t2", "wst_spec"]]
CFG += [("v2", l, 1e-3, 0) for l in ["wst_nu10", "ar_t2_nu10", "wst_mse1", "ar_t2_mse1", "ar_t2_mse03"]]
os.makedirs("results_fix", exist_ok=True)
data = E.load_ett("ETTm1"); t0 = time.time()
jobs = [(c, s) for c in CFG for s in ([0] if os.environ.get('QUICK') else [0, 1, 2])]
for i, ((tag, loss, lr, wu), seed) in enumerate(jobs):
    if i % 2 != part: continue
    fn = f"results_fix/ETTm1_dlinear_{tag}_{loss}_s{seed}.json"
    if os.path.exists(fn): continue
    r = E.run(data, "dlinear", loss, seed, lr=lr, warmup=wu, epochs=15, patience=3)
    r.update(tag=tag, loss=loss, lr=lr, warmup=wu); json.dump(r, open(fn, "w"))
    print(f"[{time.time()-t0:5.0f}s] {tag} {loss} s{seed}: test {r['test_mse']:.4f} ep {r['epochs_run']} best {r['best_epoch']+1} ({r['time_s']:.0f}s)", flush=True)
print("DONE", part)
