import numpy as np
from scipy.special import gammaln
from scipy.linalg import circulant
rng = np.random.default_rng(0)
np.set_printoptions(precision=6, suppress=True)

# P1: t NLL equals -log density of scipy multivariate_t (up to the (H/2)log(pi) we drop in code)
from scipy.stats import multivariate_t
H = 6; A = rng.normal(size=(H, H)); S = A @ A.T + H*np.eye(H); L = np.linalg.cholesky(S); nu = 5.3
r = rng.normal(size=H) * 2; z = np.linalg.solve(L, r)
code = 0.5*(nu+H)*np.log1p(z@z/nu) + np.log(np.diag(L)).sum() + gammaln(nu/2) - gammaln((nu+H)/2) + 0.5*H*np.log(nu)
ref = -multivariate_t(loc=np.zeros(H), shape=S, df=nu).logpdf(r)
print("P1 code NLL + (H/2)log(pi) - scipy NLL =", code + 0.5*H*np.log(np.pi) - ref)

# P2: nu -> inf limit equals Gaussian NLL (with dropped constants: diff -> (H/2) log 2)
for nu_ in [1e2, 1e4, 1e6]:
    c = 0.5*(nu_+H)*np.log1p(z@z/nu_) + np.log(np.diag(L)).sum() + gammaln(nu_/2) - gammaln((nu_+H)/2) + 0.5*H*np.log(nu_)
    g = 0.5*z@z + np.log(np.diag(L)).sum()
    print("P2 nu", nu_, "t - gauss =", c - g, " (H/2)log2 =", 0.5*H*np.log(2))

# P3: bounded influence: max over s of (nu+H)s/(nu+s^2) = (nu+H)/(2 sqrt(nu)) at s = sqrt(nu)
s = np.linspace(0, 1e3, 2_000_001); f = (nu+H)*s/(nu+s**2)
print("P3 numeric max", f.max(), "at s", s[f.argmax()], "| formula", (nu+H)/(2*np.sqrt(nu)), "at", np.sqrt(nu))
# finite-difference gradient check of rho
def rho(zv): return 0.5*(nu+H)*np.log1p(zv@zv/nu)
zz = rng.normal(size=H); eps = 1e-6
g_fd = np.array([(rho(zz+eps*e)-rho(zz-eps*e))/(2*eps) for e in np.eye(H)])
print("P3 grad formula vs FD max abs diff", np.abs((nu+H)*zz/(nu+zz@zz) - g_fd).max())

# P4: GLS == OLS for identical regressors, shared Sigma; differs with channel-specific Sigma + shared weights
N, p, Hh = 400, 5, 4
X = rng.normal(size=(N, p)); B = rng.normal(size=(p, Hh))
A1 = rng.normal(size=(Hh, Hh)); S1 = A1@A1.T + 0.5*np.eye(Hh)
E = rng.multivariate_normal(np.zeros(Hh), S1, size=N); Y = X@B + E
ols = np.linalg.solve(X.T@X, X.T@Y)
Si = np.linalg.inv(S1)
K = np.kron(Si, X.T@X); rhs = (X.T@Y@Si).T.reshape(-1)   # vec(X'Y Si) column-major
gls = np.linalg.solve(K, (X.T@Y@Si).reshape(-1, order="F")).reshape(p, Hh, order="F")
print("P4 shared Sigma: max|GLS-OLS| =", np.abs(gls-ols).max())
# two 'channels' with different Sigma, shared B
A2 = rng.normal(size=(Hh, Hh)); S2 = A2@A2.T + 0.5*np.eye(Hh); S2 *= 8
X2 = rng.normal(size=(N, p)); Y2 = X2@B + rng.multivariate_normal(np.zeros(Hh), S2, size=N)
# GLS with shared B across the two channels: minimise sum_c sum_n r' Si_c r  => normal equations in vec(B)
Si2 = np.linalg.inv(S2)
Kc = np.kron(Si, X.T@X) + np.kron(Si2, X2.T@X2)
bc = (X.T@Y@Si).reshape(-1, order="F") + (X2.T@Y2@Si2).reshape(-1, order="F")
Bg = np.linalg.solve(Kc, bc).reshape(p, Hh, order="F")
Xs = np.vstack([X, X2]); Ys = np.vstack([Y, Y2]); Bo = np.linalg.solve(Xs.T@Xs, Xs.T@Ys)
print("P4b per-channel Sigma, shared weights: max|GLS-OLS| =", np.abs(Bg-Bo).max())

# P5: circulant: quadratic form and log det via orthonormal rFFT with weights w
H = 96; k = np.arange(H//2+1)
lam = np.exp(rng.normal(size=H//2+1)*0.5)
full = np.concatenate([lam, lam[1:-1][::-1]])        # symmetric spectrum, length H
Sig = np.real(np.fft.ifft(full))                      # first column
C = circulant(np.real(np.fft.ifft(full) * 1.0))
# build Sigma = F* diag(full) F with orthonormal F
F = np.fft.fft(np.eye(H), norm="ortho"); Sig = np.real(F.conj().T @ np.diag(full) @ F)
print("P5 circulant? sym:", np.allclose(Sig, Sig.T), " circulant:", np.allclose(Sig, circulant(Sig[:, 0])))
r = rng.normal(size=H); R = np.fft.rfft(r, norm="ortho"); w = np.full(H//2+1, 2.0); w[0] = w[-1] = 1.0
print("P5 quad form direct vs spectral:", r@np.linalg.solve(Sig, r), np.sum(w*np.abs(R)**2/lam))
print("P5 logdet direct vs spectral:", np.linalg.slogdet(Sig)[1], np.sum(w*np.log(lam)))

# P6: Fisher consistency: E[(nu+H) r r'/(nu+delta)] = Sigma for r ~ t_nu(0, Sigma)
H = 4; nu = 6.0; A = rng.normal(size=(H, H)); S0 = A@A.T + np.eye(H)
n = 4_000_000; g = rng.gamma(nu/2, 2/nu, size=n); zr = rng.normal(size=(n, H)) / np.sqrt(g)[:, None]
Lc = np.linalg.cholesky(S0); rr = zr @ Lc.T
d = np.einsum("ij,jk,ik->i", rr, np.linalg.inv(S0), rr)
M = ((nu+H)/(nu+d))[:, None, None] * rr[:, :, None]*rr[:, None, :]
print("P6 max|E[...] - Sigma| / max|Sigma| =", np.abs(M.mean(0)-S0).max()/np.abs(S0).max())
# E[u] = H/(H+nu) with u=delta/(nu+delta)
print("P6 E[delta/(nu+delta)] =", (d/(nu+d)).mean(), " H/(H+nu) =", H/(H+nu))

# P7: MM majorisation: log(nu+d) <= log(nu+d0) + (d-d0)/(nu+d0)
d0 = rng.uniform(0, 50, 100000); dd = rng.uniform(0, 50, 100000); nu = 6.0
print("P7 max violation:", (np.log(nu+dd) - np.log(nu+d0) - (dd-d0)/(nu+d0)).max(), "(must be <= 0)")

# P8: Gaussian MLE of Sigma is E[rr'] ; quadratic-only objective collapses
S_try = np.cov(rr.T, bias=True)
print("P8 sample cov (gauss MLE) vs S0*nu/(nu-2):", np.abs(S_try - S0*nu/(nu-2)).max())
