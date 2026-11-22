"""Per-horizon-step test error and Student-t weights on training windows (seed 0, DLinear)."""
import numpy as np, json, ettlib as E, e_lib as X
out = {}
for ds in ["ETTh1", "ETTh2"]:
    d = E.load_data(ds)
    for l in ["mse", "fredf_off", "timeo1_off", "wst", "wst_spec", "ar_t2"]:
        r, a = E.run(d, "dlinear", l, 0, return_artifacts=True)
        o = {"step_mse": (a["resid"] ** 2).mean((0, 1)).tolist(), "test_mse": r["test_mse"]}
        if l == "ar_t2":
            nu = r["hist"]["nu"][-1]; S = X.sigma_from_lp(a["lp"], "ar2", 96)
            rt = a["resid_train"].astype(np.float64); Lc = np.linalg.cholesky(S)
            dl = np.stack([np.sum(np.linalg.solve(Lc[c], rt[:, c].T) ** 2, 0) for c in range(rt.shape[1])], 1)
            w = (nu + 96) / (nu + dl); o.update(nu=nu, weights=w.ravel().round(4).tolist(), win_mse=(rt ** 2).mean(2).ravel().round(4).tolist())
        out[f"{ds}|{l}"] = o; print(ds, l, round(r["test_mse"], 4), flush=True)
json.dump(out, open("/home/claude/phase4/perstep.json", "w"))
