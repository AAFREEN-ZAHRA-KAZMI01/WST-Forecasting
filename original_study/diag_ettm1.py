import numpy as np, json, glob, sys
import ettlib as E
for ds in ["ETTh1", "ETTm1"]:
    d = E.load_ett(ds)
    res, art = E.run(d, "dlinear", "mse", 0, return_artifacts=True)
    r = art["resid"]                                      # (n, C, H) test residuals of the MSE model
    r = r - r.mean(0, keepdims=True) * 0                   # keep as is
    H = r.shape[-1]
    def acf(k): return float(np.mean([np.corrcoef(r[:, c, :-k].ravel(), r[:, c, k:].ravel())[0, 1] for c in range(r.shape[1])]))
    # partial autocorrelations via Durbin-Levinson on pooled autocovariances
    g = np.array([np.mean(r[:, :, :H - k] * r[:, :, k:]) for k in range(0, 17)]); rho = g / g[0]
    phi = np.zeros(17); pacf = []; prev = np.zeros(0)
    for m in range(1, 17):
        num = rho[m] - (prev * rho[m - 1:0:-1]).sum() if m > 1 else rho[1]
        den = 1 - (prev * rho[1:m]).sum() if m > 1 else 1.0
        k = num / den; prev = np.concatenate([prev - k * prev[::-1], [k]]); pacf.append(k)
    kurt = float(np.mean([((x - x.mean()) ** 4).mean() / x.var() ** 2 for x in r.reshape(-1, H)[:, :].T[:1]])) if False else None
    z = (r - r.mean()) / r.std(); excess_kurt = float(np.mean(z ** 4) - 3)
    h = res["hist"]
    print(f"{ds}: test MSE {res['test_mse']:.4f} | ACF lag1 {acf(1):.3f} lag5 {acf(5):.3f} lag20 {acf(20):.3f} lag60 {acf(60):.3f}")
    print("   PACF 1..8:", np.round(pacf[:8], 3), "| residual excess kurtosis %.2f" % excess_kurt)
    print("   epochs", res["epochs_run"], "best_epoch", res["best_epoch"] + 1, "val", np.round(h["val_mse"][:8], 4))
    # per-horizon residual variance profile (does error variance grow along the horizon?)
    v = (r ** 2).mean((0, 1)); print("   residual var at h=1, 24, 48, 96: %.3f %.3f %.3f %.3f" % (v[0], v[23], v[47], v[95]))
