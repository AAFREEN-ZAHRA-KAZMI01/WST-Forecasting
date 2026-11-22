"""B4: synthetic data with known truth (multivariate-t errors with AR(2) Toeplitz scale). Resumable."""
import json, os, math, numpy as np, jax, ettlib as E, e_lib as X
Q = os.environ.get("QUICK") == "1"     # reduced grid
os.makedirs("results_e/syn", exist_ok=True)
K1, K2, SC = 0.8, -0.3, 0.3
for nu0 in ([3.0] if Q else [3.0, 6.0, float("inf")]):
    for n in ([2000] if Q else [500, 2000, 8000]):
        for seed in ([0] if Q else [0, 1, 2]):
            data, S0, e_te = X.make_synthetic(n, nu0, K1, K2, SC, seed)
            oracle = float(np.mean(e_te ** 2))
            for l in ["mse", "wgauss", "abl_g_ar2", "wst", "wst_spec", "ar_t2"]:
                f = f"results_e/syn/nu{nu0}_n{n}_{l}_s{seed}.json"
                if os.path.exists(f): continue
                ep = min(400, max(15, math.ceil(6000 / (n // 32))))
                r, art = E.run(data, "dlinear", l, seed, epochs=ep, patience=10**6, select="last", return_artifacts=True)
                out = {"nu0": nu0, "n": n, "loss": l, "seed": seed, "test_mse": r["test_mse"], "oracle_mse": oracle, "epochs": ep}
                cov = {"wgauss": "full", "abl_g_ar2": "ar2", "wst": "full", "wst_spec": "spec", "ar_t2": "ar2"}.get(l)
                if cov:
                    S = X.sigma_from_lp(art["lp"], cov, 96)[0]
                    target = S0 if (l in ("wst", "wst_spec", "ar_t2") or math.isinf(nu0)) else S0 * nu0 / (nu0 - 2)   # t-scale vs covariance
                    cr = lambda A: A / np.sqrt(np.outer(np.diag(A), np.diag(A)))
                    out.update({"sigma_rel_err": float(np.linalg.norm(S - target) / np.linalg.norm(target)),
                                "corr_rel_err": float(np.linalg.norm(cr(S) - cr(S0)) / np.linalg.norm(cr(S0)))})
                    if cov == "ar2":
                        out["kappa"] = (0.999 * np.tanh(np.asarray(art["lp"]["th"][0]))).tolist()
                if l in ("wst", "wst_spec", "ar_t2"):
                    out["nu_hat"] = r["hist"]["nu"][-1]
                json.dump(out, open(f, "w")); print(nu0, n, seed, l, round(r["test_mse"] / oracle, 4), out.get("nu_hat"), out.get("kappa"), flush=True)
