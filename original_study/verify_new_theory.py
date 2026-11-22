"""Numerical checks for Theorems B (label-contamination influence) and C (d/(2n) excess-risk law)."""
import numpy as np
from scipy.optimize import minimize
rng = np.random.default_rng(0)
np.set_printoptions(precision=5, suppress=True)

# ---------------- Theorem B: bias of a linear multi-output regression under a point contamination ----------------
N, p, H, nu = 4000, 2, 3, 5.0
X = rng.normal(size=(N, p)); B0 = np.array([[1.0, -0.5, 0.3], [0.2, 0.8, -1.0]])
t_noise = rng.standard_t(nu, size=(N, H)) * 0.7            # heavy-tailed label noise, Sigma = 0.49 I
Y = X @ B0 + t_noise
s2 = 0.49
def mse_obj(b, X, Y, w=None):
    R = Y - X @ b.reshape(p, H); return np.mean(0.5 * np.sum(R**2, 1) / s2)
def t_obj(b, X, Y):
    R = Y - X @ b.reshape(p, H); q = np.sum(R**2, 1) / s2; return np.mean(0.5 * (nu + H) * np.log1p(q / nu))
def fit(obj, extra, eps, b_init):
    x0, y0 = extra
    f = lambda b: (1 - eps) * obj(b, X, Y) + eps * obj(b, x0[None], y0[None])
    return minimize(f, b_init, method="BFGS", options={"gtol": 1e-10}).x
b_mse0 = fit(mse_obj, (X[0], Y[0]), 0.0, np.zeros(p * H)); b_t0 = fit(t_obj, (X[0], Y[0]), 0.0, b_mse0)
x0 = np.array([1.0, 1.0]); eps = 0.01
print("Theorem B: ||beta_eps - beta_0|| for contamination mass eps=0.01 at (x0, y0 = f(x0) + shift*e1)")
print(" shift   MSE-bias   t-bias   | MSE-bias/eps  t-bias/eps | IF-bound for t (not tight) ")
for shift in [2, 5, 10, 30, 100, 1000]:
    y0 = x0 @ B0 + shift * np.array([1.0, 0, 0])
    bm = fit(mse_obj, (x0, y0), eps, b_mse0); bt = fit(t_obj, (x0, y0), eps, b_t0)
    print(f" {shift:5d}  {np.linalg.norm(bm-b_mse0):9.5f}  {np.linalg.norm(bt-b_t0):8.5f}  |  {np.linalg.norm(bm-b_mse0)/eps:9.3f}  {np.linalg.norm(bt-b_t0)/eps:10.4f}")
print(" -> MSE bias grows linearly with the outlier distance; the t-loss bias is bounded and then redescends toward 0.")

# ---------------- Theorem C: excess KL of an MLE ~ d/(2n) (full covariance, d = H(H+1)/2) ----------------
def kl(S0, S): H = len(S0); return 0.5 * (np.trace(np.linalg.solve(S, S0)) - H + np.linalg.slogdet(S)[1] - np.linalg.slogdet(S0)[1])
for H_, n_ in [(10, 4000), (20, 20000), (30, 40000)]:
    A = rng.normal(size=(H_, H_)); S0 = A @ A.T + H_ * np.eye(H_); Lc = np.linalg.cholesky(S0); ks = []
    for _ in range(60):
        R = rng.normal(size=(n_, H_)) @ Lc.T; S = R.T @ R / n_; ks.append(kl(S0, S))
    d = H_ * (H_ + 1) // 2
    print(f"Theorem C: H={H_:2d} n={n_:5d}  mean excess KL = {np.mean(ks):.5f}   d/(2n) = {d/(2*n_):.5f}")
n = 8545; print("per-window excess KL (nats) at n=8545:  full Sigma d=4656 ->", round(4656/(2*n), 4), "| spectral d=49 ->", round(49/(2*n), 4), "| AR(8) d=9 ->", round(9/(2*n), 5))
