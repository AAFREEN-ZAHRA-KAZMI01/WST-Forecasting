"""Notebook E helpers: probabilistic scoring, mechanism statistics, synthetic data with known truth."""
import numpy as np, jax, jax.numpy as jnp
from scipy.special import gammaln, betaln
from scipy.stats import t as student_t, norm, kurtosis
import ettlib as E

T_LOSSES = {"wst": "full", "wst_diag": "diag", "wst_iso": "iso", "wst_spec": "spec", "ar_t2": "ar2", "ar_t": "ar8"}

def sigma_from_lp(lp, cov, H):
    """Predictive scale matrices Sigma_c (C,H,H) implied by the learned loss parameters."""
    lp = jax.tree.map(jnp.asarray, lp)
    if cov in ("full", "diag", "iso"):
        Lm, _ = E.chol_factor(lp, cov); Lm = np.asarray(Lm, np.float64); return Lm @ np.swapaxes(Lm, -1, -2)
    if cov == "spec":
        lam = np.asarray(jax.nn.softplus(lp["lam"]) + 1e-2, np.float64)           # (C, H/2+1) eigenvalues of the circulant
        c = np.fft.irfft(lam, n=H, axis=-1)                                      # first column of the circulant
        idx = (np.arange(H)[:, None] - np.arange(H)[None]) % H
        return c[:, idx]
    if cov.startswith("ar"):
        Linv, _ = E.ar_factors(lp, H); Li = np.linalg.inv(np.asarray(Linv, np.float64)); return Li @ np.swapaxes(Li, -1, -2)
    raise ValueError(cov)

def _crps_gauss(z):  return z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)
def _crps_t(z, nu):  # closed form CRPS of a standard Student-t (Jordan, Krueger & Lerch 2019, scoringRules)
    return (z * (2 * student_t.cdf(z, nu) - 1) + 2 * student_t.pdf(z, nu) * (nu + z ** 2) / (nu - 1)
            - 2 * np.sqrt(nu) * np.exp(betaln(0.5, nu - 0.5) - 2 * betaln(0.5, nu / 2)) / (nu - 1))

LEVELS = (0.5, 0.8, 0.9, 0.95)
def score(r, S, nu=None):
    """r (N,C,H) test residuals; S (C,H,H) scale matrix; nu=None -> Gaussian with covariance S, else multivariate t."""
    N, C, H = r.shape
    Lc = np.linalg.cholesky(S); logdet = 2 * np.sum(np.log(np.diagonal(Lc, axis1=-2, axis2=-1)), -1)        # (C,)
    z = np.stack([np.linalg.solve(Lc[c], r[:, c].T).T for c in range(C)], 1); d = np.sum(z ** 2, -1)       # (N,C)
    s = np.sqrt(np.diagonal(S, axis1=-2, axis2=-1))[None]                                                     # (1,C,H)
    u = r / s
    if nu is None:
        nll = 0.5 * (H * np.log(2 * np.pi) + logdet[None] + d); crps = s * _crps_gauss(u); q = {a: norm.ppf(0.5 + a / 2) for a in LEVELS}
    else:
        nll = -(gammaln((nu + H) / 2) - gammaln(nu / 2) - 0.5 * H * np.log(nu * np.pi) - 0.5 * logdet[None] - 0.5 * (nu + H) * np.log1p(d / nu))
        crps = s * _crps_t(u, nu); q = {a: student_t.ppf(0.5 + a / 2, nu) for a in LEVELS}
    cov = {a: float(np.mean(np.abs(u) <= q[a])) for a in LEVELS}
    return {"nll": float(np.mean(nll) / H), "crps": float(np.mean(crps)), **{f"cov{int(a*100)}": cov[a] for a in LEVELS},
            "cal_err": float(np.mean([abs(cov[a] - a) for a in LEVELS])), "width90": float(np.mean(2 * q[0.9] * s))}

def prob_eval(loss_name, art, res_nu):
    """Native predictive distribution for our t-losses; post-hoc Gaussians (from validation residuals) for every method."""
    r, rv = art["resid"].astype(np.float64), art["resid_val"].astype(np.float64)
    C, H = r.shape[1], r.shape[2]
    out = {}
    var = rv.var(0)                                                                         # (C,H)
    out["posthoc_gauss_diag"] = score(r, np.stack([np.diag(v) for v in var]))
    Sv = np.stack([np.cov(rv[:, c].T) for c in range(C)]); Sv += 1e-3 * np.mean(var) * np.eye(H)
    out["posthoc_gauss_full"] = score(r, Sv)
    if loss_name in T_LOSSES:
        S = sigma_from_lp(art["lp"], T_LOSSES[loss_name], H); nu = res_nu
        out["native_t"] = score(r, S + 1e-9 * np.eye(H), nu)
    return out

def mech_stats(loss_name, art, nu):
    r, rt = art["resid"], art["resid_train"]
    C, H = r.shape[1], r.shape[2]
    corr = np.mean([np.corrcoef(r[:, c].T) for c in range(C)], 0)
    off = np.abs(corr[~np.eye(H, dtype=bool)]).mean()
    st = {"kurt_test": float(np.mean([kurtosis(r[:, c].ravel()) for c in range(C)])), "kurt_train": float(np.mean([kurtosis(rt[:, c].ravel()) for c in range(C)])),
          "var_ratio_test_train": float(np.mean(r.var((0, 2)) / rt.var((0, 2)))), "raw_offdiag_corr": float(off),
          "lag1_corr": float(np.mean(np.diagonal(corr, 1)))}
    if loss_name in T_LOSSES:
        S = sigma_from_lp(art["lp"], T_LOSSES[loss_name], H) + 1e-9 * np.eye(H)
        Lc = np.linalg.cholesky(S)
        z = np.stack([np.linalg.solve(Lc[c], r[:, c].T).T for c in range(C)], 1); d = np.sum(z ** 2, -1)
        zt = np.stack([np.linalg.solve(Lc[c], rt[:, c].T).T for c in range(C)], 1); dt = np.sum(zt ** 2, -1)
        w = (nu + H) / (nu + d)                                                               # t-weights (Theorem 4a) on test windows
        st.update({"white_offdiag_corr": float(np.mean([np.abs(np.corrcoef(z[:, c].T)[~np.eye(H, dtype=bool)]).mean() for c in range(C)])),
                   "mahal_test_over_H": float(np.mean(d) / H), "mahal_train_over_H": float(np.mean(dt) / H), "frac_weight_below_half": float(np.mean(w < 0.5)),
                   "sigma_corr": (S[0] / np.sqrt(np.outer(np.diag(S[0]), np.diag(S[0])))).round(4).tolist() if loss_name == "wst" else None})
    return st, corr.round(4).tolist()

# ---------------- synthetic data with known ground truth -----------------
def ar2_cov(k1, k2, H, v0=1.0):
    """Toeplitz covariance of a stationary AR(2) with partial autocorrelations (k1, k2) and marginal variance v0."""
    p1 = k1 * (1 - k2); p2 = k2                                                      # AR coefficients from PACF (Durbin-Levinson)
    rho = np.zeros(H); rho[0] = 1; rho[1] = p1 / (1 - p2)
    for h in range(2, H): rho[h] = p1 * rho[h - 1] + p2 * rho[h - 2]
    idx = np.abs(np.arange(H)[:, None] - np.arange(H)[None]); return v0 * rho[idx]

def make_synthetic(n_train, nu0, k1=0.8, k2=-0.3, scale=0.3, seed=0, L=96, H=96, n_val=1000, n_test=2000):
    """x: noisy period-24 sine windows; y = last observed period repeated (exactly representable by DLinear)
    + e, where e ~ multivariate t(nu0, Sigma0) with AR(2) Toeplitz scale Sigma0 (nu0 = inf -> Gaussian)."""
    rng = np.random.RandomState(seed); S0 = ar2_cov(k1, k2, H, scale ** 2); L0 = np.linalg.cholesky(S0)
    def gen(n):
        ph = rng.uniform(0, 2 * np.pi, n)[:, None]; amp = rng.uniform(0.5, 1.5, n)[:, None]
        t = np.arange(L + H)[None]; base = amp * np.sin(2 * np.pi * t / 24 + ph) + 0.1 * rng.randn(n, L + H)
        x = base[:, :L]; y_clean = np.concatenate([x[:, -24:]] * (H // 24), 1)
        g = rng.randn(n, H) @ L0.T
        s = np.ones((n, 1)) if np.isinf(nu0) else rng.gamma(nu0 / 2, 2 / nu0, (n, 1))
        e = g / np.sqrt(s)
        return x[:, None].astype(np.float32), (y_clean + e)[:, None].astype(np.float32), e
    tr, va, te = gen(n_train), gen(n_val), gen(n_test)
    return {"train": tr[:2], "val": va[:2], "test": te[:2]}, S0, te[2]
