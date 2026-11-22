"""Check: the Levinson-Durbin whitening in ettlib.ar_factors equals the exact Toeplitz AR(p) covariance."""
import numpy as np, jax, jax.numpy as jnp
import ettlib as E
from scipy.linalg import toeplitz
rng = np.random.default_rng(1); H = 96; p = 8; C = 3
th = rng.normal(size=(C, p)) * 1.2
lp = {"th": jnp.asarray(th), "g": jnp.asarray(rng.normal(size=C)), "eta": jnp.array(0.0)}
Linv, hld = E.ar_factors(lp)
Linv = np.asarray(Linv, dtype=np.float64); kap = 0.999 * np.tanh(th); v0 = np.log1p(np.exp(np.asarray(lp["g"]))) + 1e-3
for c in range(C):
    # independent construction: Levinson -> phi^{(p)}, innovation variance; autocovariances by recursion; Toeplitz Sigma
    phi = np.zeros(0); v = v0[c]
    for m in range(p):
        k = kap[c, m]; phi = np.concatenate([phi - k * phi[::-1], [k]]); v = v * (1 - k * k)
    sigma2 = v
    # autocovariances: gamma_0 = v0 by construction; gamma_k from Yule-Walker recursion
    g = np.zeros(H); g[0] = v0[c]
    # solve first p autocovariances from Yule-Walker with gamma_0 fixed: gamma_k = sum_j phi_j gamma_{|k-j|}, k=1..p
    A = np.zeros((p, p)); b = np.zeros(p)
    for k in range(1, p + 1):
        for j in range(1, p + 1):
            idx = abs(k - j)
            if idx == 0: b[k - 1] += phi[j - 1] * g[0]
            else: A[k - 1, idx - 1] += phi[j - 1]
        A[k - 1, k - 1] -= 1.0
    g[1:p + 1] = np.linalg.solve(A, -b)
    for k in range(p + 1, H): g[k] = sum(phi[j - 1] * g[k - j] for j in range(1, p + 1))
    S = toeplitz(g)
    W = Linv[c].T @ Linv[c]                                   # = Sigma^{-1} claimed
    print(f"channel {c}: max|W - Sigma^-1| / max|Sigma^-1| = {np.abs(W - np.linalg.inv(S)).max() / np.abs(np.linalg.inv(S)).max():.2e}"
          f" | logdet: {2*float(hld[c]):.6f} vs {np.linalg.slogdet(S)[1]:.6f} | min eig(S) = {np.linalg.eigvalsh(S).min():.3e}")
