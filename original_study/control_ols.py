"""Closed-form linear reference: DLinear is a re-parametrisation of a full linear map x(96)->y(96),
so its MSE optimum is the OLS solution. Ridge strength chosen on the validation set."""
import json, numpy as np
import ettlib as E
out = {}
for ds in ["ETTh1", "ETTh2"]:
    d = E.load_ett(ds)
    for tag, p in [("clean", 0.0), ("contam", 0.10)]:
        res = []
        for seed in range(5):
            xtr, ytr = d["train"]
            ytr = E.contaminate(ytr, p, 3.0, np.random.RandomState(1000 + seed))
            X = np.concatenate([xtr.reshape(-1, 96), np.ones((xtr.shape[0] * xtr.shape[1], 1), np.float32)], 1).astype(np.float64)
            Y = ytr.reshape(-1, 96).astype(np.float64)
            G, B = X.T @ X, X.T @ Y
            def ev(W, split):
                x, y = d[split]
                Xs = np.concatenate([x.reshape(-1, 96), np.ones((x.shape[0] * x.shape[1], 1))], 1)
                e = Xs @ W - y.reshape(-1, 96)
                return float((e ** 2).mean()), float(np.abs(e).mean())
            best = None
            for lam in [0, 1, 10, 100, 1e3, 1e4, 1e5]:
                W = np.linalg.solve(G + lam * np.eye(G.shape[0]), B)
                v = ev(W, "val")[0]
                if best is None or v < best[0]:
                    best = (v, lam, W)
            ols = ev(np.linalg.solve(G, B), "test"); rid = ev(best[2], "test")
            res.append({"seed": seed, "ols_test_mse": ols[0], "ols_test_mae": ols[1], "ridge_lambda": best[1],
                        "ridge_test_mse": rid[0], "ridge_test_mae": rid[1]})
        out[f"{ds}_{tag}"] = res
        m = lambda k: np.mean([r[k] for r in res])
        print(ds, tag, f"OLS test mse {m('ols_test_mse'):.4f} mae {m('ols_test_mae'):.4f} | ridge mse {m('ridge_test_mse'):.4f} mae {m('ridge_test_mae'):.4f} lam {[r['ridge_lambda'] for r in res]}")
json.dump(out, open("results_linear_reference.json", "w"), indent=1)
