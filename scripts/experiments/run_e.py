"""Notebook E main queue. usage: python run_e.py <worker> <n_workers> [block ...]   (resumable)
blocks: P (probabilistic), M (mechanism), R (robustness), T1/T2 (fair tuning), D (datasets), PT (PatchTST). H720 runs via run_e_h720.py"""
import sys, json, os, numpy as np, ettlib as E, e_lib as X
W, NW = int(sys.argv[1]), int(sys.argv[2]); BL = sys.argv[3:] or ["P", "M", "R", "T1", "D", "PT"]
Q = os.environ.get("QUICK") == "1"     # reduced grid: 1 seed, DLinear, fewer datasets
NS = 1 if Q else 3
MQ = ["dlinear"] if Q else ["dlinear", "mlp"]
OFF = ["mse", "fredf_off", "timeo1_off", "distdf_off", "wst", "wst_spec", "ar_t2"]
jobs = []
def J(block, ds, model, loss, seed, art=False, tag=None, **kw):
    jobs.append(dict(block=block, ds=ds, model=model, loss=loss, seed=seed, art=art, tag=tag or "", kw=kw))
if "P" in BL:
    for ds in ["ETTh1", "ETTh2"]:
        for m in MQ:
            for l in OFF:
                for s in range(NS): J("P", ds, m, l, s, art=True)
if "M" in BL:
    for l in ([] if Q else ["mse", "wst", "wst_spec", "ar_t2", "ar_t"]):
        for s in range(3): J("M", "ETTm1", "dlinear", l, s, art=True)
    for l in ["ar_t"]:
        for ds in ["ETTh1", "ETTh2"]: J("M", ds, "dlinear", l, 0, art=True)
    for a, b in [("wst", "abl_t_full_nold"), ("wst_spec", "abl_t_spec_nold"), ("ar_t2", "abl_t_ar2_nold")]:
        for l in (a, b): J("M", "ETTh2", "dlinear", l, 0, tag="hld")
if "R" in BL:
    for ds in (["ETTh1"] if Q else ["ETTh1", "ETTh2"]):
        for kind, ps, amp in [("gauss", [0.3], 3.0), ("cauchy", [0.1, 0.3], 1.0)]:
            for p in ps:
                for l in ["mse", "fredf_off", "timeo1_off", "wst", "wst_spec", "ar_t2"]:
                    for s in range(NS): J("R", ds, "dlinear", l, s, tag=f"{kind}{p}", contam_p=p, contam_amp=amp, contam_kind=kind)
if "T1" in BL:
    grid = [(f"fredf_off_a{a}", 3e-3) for a in (0.2, 0.5, 0.8, 1.0)] + [(f"timeo1_off_a{a}", 3e-3) for a in (0.2, 0.5, 0.8, 1.0)] + \
           [(f"distdf_off_a{a}", 3e-3) for a in (0.005, 0.05, 0.2, 0.5)] + [(l, lr) for l in ("wst", "wst_spec", "ar_t2") for lr in (1e-3, 3e-3, 1e-2)]
    for ds in (["ETTh1"] if Q else ["ETTh1", "ETTh2"]):
        for m in MQ:
            for l, lr in grid: J("T1", ds, m, l, 0, tag=f"lrl{lr}", lr_loss=lr)
if "T2" in BL:   # best config per method/cell from T1 (validation MSE), seeds 1-2
    import glob
    T1 = [json.load(open(f)) for f in glob.glob("results_e/T1/*.json")]
    meth = lambda l: l.split("_a")[0] if l.startswith(("fredf_off", "timeo1_off", "distdf_off")) else l
    best = {}
    for r in T1:
        k = (r["ds"], r["model"], meth(r["loss"]))
        if k not in best or r["best_val_mse"] < best[k]["best_val_mse"]: best[k] = r
    for (ds, m, _), r in best.items():
        for s in ((1,) if Q else (1, 2)): J("T2", ds, m, r["loss"], s, tag=r["tag"], lr_loss=r["kw"]["lr_loss"])
if "D" in BL:
    for ds in ["ETTm2", "exchange_rate"]:
        for l in (["mse", "fredf_off", "wst_spec", "ar_t2"] if Q else OFF):
            for s in range(NS): J("D", ds, "dlinear", l, s)
    for l in ([] if Q else ["mse", "fredf_off", "timeo1_off", "wst_spec", "ar_t2", "wst"]): J("D", "electricity", "dlinear", l, 0, epochs=6, patience=2)
if "PT" in BL:
    for ds in ["ETTh1", "ETTh2"]:
        for l in ["mse", "fredf_off", "timeo1_off", "wst_spec", "ar_t2"]:
            for s in range(2): J("PT", ds, "patchtst", l, s)
cache = {}
order = list(enumerate(jobs))[::-1] if os.environ.get("REVERSE") else list(enumerate(jobs))
for i, j in order:
    if i % NW != W: continue
    f = f"results_e/{j['block']}/{j['ds']}_{j['model']}_{j['loss']}_{j['tag']}_s{j['seed']}.json"
    if os.path.exists(f): continue
    os.makedirs(os.path.dirname(f), exist_ok=True)
    if j["ds"] not in cache: cache.clear(); cache[j["ds"]] = E.load_data(j["ds"], stride=4 if j["ds"] in ("electricity", "traffic") else 1)
    out = E.run(cache[j["ds"]], j["model"], j["loss"], j["seed"], return_artifacts=j["art"], **j["kw"])
    r, art = (out if j["art"] else (out, None))
    r.update(block=j["block"], ds=j["ds"], model=j["model"], loss=j["loss"], tag=j["tag"], kw=j["kw"])
    if art is not None:
        nu = r["hist"]["nu"][-1] if r["hist"]["nu"] and r["hist"]["nu"][-1] is not None else None
        r["prob"] = X.prob_eval(j["loss"], art, nu)
        r["mech"], corr = X.mech_stats(j["loss"], art, nu)
        if j["seed"] == 0:
            r["resid_corr"] = corr
            if j["loss"] == "wst_spec": r["lam"] = np.asarray(art["lp"]["lam"]).round(5).tolist()
            if j["loss"].startswith("ar_t"): r["kappa"] = (0.999 * np.tanh(np.asarray(art["lp"]["th"]))).round(4).tolist()
    json.dump(r, open(f, "w"), default=float)
    print(j["block"], j["ds"], j["model"], j["loss"], j["tag"], j["seed"], round(r["test_mse"], 4), flush=True)
