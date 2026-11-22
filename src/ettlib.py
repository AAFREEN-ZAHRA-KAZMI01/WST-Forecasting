# [lib 01] imports and constants
"""Phase 2 library: data, backbones, baseline losses and the proposed WST-Loss (JAX).

Everything here is our own re-implementation (simplified) of the compared methods;
it is NOT the authors' official code and hyper-parameters are not tuned per the
original protocols.
"""
import json, os, time
import numpy as np
import jax, jax.numpy as jnp
import optax
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import gammaln

L_IN, H_OUT = 96, int(os.environ.get("ETT_H", 96))

# [lib 02] data pipeline
# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_ett(name, root="data"):
    import pandas as pd
    df = pd.read_csv(os.path.join(root, f"{name}.csv"))
    data = df.iloc[:, 1:].values.astype(np.float32)          # (T, 7)
    mult = 4 if name.startswith("ETTm") else 1                 # 15-min data: 4x more points per hour
    n_tr, n_va, n_te = 12 * 30 * 24 * mult, 4 * 30 * 24 * mult, 4 * 30 * 24 * mult  # standard ETT split
    b1 = [0, n_tr - L_IN, n_tr + n_va - L_IN]
    b2 = [n_tr, n_tr + n_va, n_tr + n_va + n_te]
    mu, sd = data[:n_tr].mean(0), data[:n_tr].std(0)
    data = (data - mu) / sd
    out = {}
    for k, (a, b) in enumerate(zip(b1, b2)):
        seg = data[a:b]
        n = len(seg) - L_IN - H_OUT + 1
        idx = np.arange(n)[:, None] + np.arange(L_IN + H_OUT)[None]
        w = seg[idx]                                           # (n, L+H, C)
        out[["train", "val", "test"][k]] = (np.transpose(w[:, :L_IN], (0, 2, 1)),   # x (n,C,L)
                                            np.transpose(w[:, L_IN:], (0, 2, 1)))   # y (n,C,H)
    return out


def load_data(name, root="data", max_channels=None, stride=1):
    """ETT*: standard 12/4/4-month split. exchange_rate / electricity / traffic (LSTNet text files, also used by
    Autoformer-style benchmarks): chronological 70/10/20 split. Standardised with training statistics."""
    if name.startswith("ETT"):
        return load_ett(name, root)
    import gzip
    data = np.loadtxt(gzip.open(os.path.join(root, f"{name}.txt.gz"), "rt"), delimiter=",").astype(np.float32)
    if max_channels: data = data[:, :max_channels]
    T = len(data); n_tr, n_te = int(T * 0.7), int(T * 0.2); n_va = T - n_tr - n_te
    b1 = [0, n_tr - L_IN, T - n_te - L_IN]; b2 = [n_tr, n_tr + n_va, T]
    mu, sd = data[:n_tr].mean(0), data[:n_tr].std(0) + 1e-8
    data = (data - mu) / sd
    out = {}
    for k, (a, b) in enumerate(zip(b1, b2)):
        seg = data[a:b]; n = len(seg) - L_IN - H_OUT + 1
        idx = np.arange(0, n, stride)[:, None] + np.arange(L_IN + H_OUT)[None]; w = seg[idx]
        out[["train", "val", "test"][k]] = (np.transpose(w[:, :L_IN], (0, 2, 1)), np.transpose(w[:, L_IN:], (0, 2, 1)))
    return out


def contaminate(y, p, amp, rng, kind="gauss"):
    """Label contamination: with prob p a training window gets noise added to all its labels.
    kind='gauss': N(0, amp^2);  kind='cauchy': amp * standard Cauchy (Student-t with 1 d.o.f., infinite variance)."""
    y = y.copy()
    if p <= 0:
        return y
    m = rng.rand(len(y)) < p
    if kind == "cauchy":
        y[m] += amp * rng.standard_cauchy(y[m].shape).astype(np.float32)
    else:
        y[m] += amp * rng.randn(*y[m].shape).astype(np.float32)
    return y

# [lib 03] backbones
# ----------------------------------------------------------------------------
# backbones (channel independent, shared weights across channels)
# ----------------------------------------------------------------------------
def init_dlinear(key):
    return {"ws": jnp.full((L_IN, H_OUT), 1.0 / L_IN), "bs": jnp.zeros(H_OUT),
            "wt": jnp.full((L_IN, H_OUT), 1.0 / L_IN), "bt": jnp.zeros(H_OUT)}


def apply_dlinear(p, x):                                       # x (M, L)
    k = 25
    pad = (k - 1) // 2
    xp = jnp.concatenate([jnp.repeat(x[:, :1], pad, 1), x, jnp.repeat(x[:, -1:], pad, 1)], 1)
    trend = jax.lax.reduce_window(xp, 0.0, jax.lax.add, (1, k), (1, 1), "VALID") / k
    seas = x - trend
    return seas @ p["ws"] + p["bs"] + trend @ p["wt"] + p["bt"]


def init_mlp(key, hidden=256):
    k1, k2 = jax.random.split(key)
    return {"w1": jax.random.normal(k1, (L_IN, hidden)) * jnp.sqrt(2.0 / L_IN), "b1": jnp.zeros(hidden),
            "w2": jax.random.normal(k2, (hidden, H_OUT)) * 0.05, "b2": jnp.zeros(H_OUT),
            "ws": jnp.full((L_IN, H_OUT), 1.0 / L_IN)}


def apply_mlp(p, x):
    mu = x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True) + 1e-5
    xn = (x - mu) / sd
    h = jax.nn.gelu(xn @ p["w1"] + p["b1"])
    out = h @ p["w2"] + p["b2"] + xn @ p["ws"]
    return out * sd + mu


# PatchTST-style backbone (Nie et al., ICLR 2023): RevIN, patching (len 16, stride 8), 2 pre-norm Transformer
# encoder layers (d=64, 4 heads, FFN 128), flatten head. Channel-independent like DLinear/MLP. No dropout.
P_LEN, P_STR, D_M, N_HEAD, D_FF, N_LAY = 16, 8, 64, 4, 128, 2
N_PATCH = (L_IN - P_LEN) // P_STR + 2                           # +1 patch from end padding (as in PatchTST)


def init_patchtst(key):
    ks = jax.random.split(key, 4 + 6 * N_LAY)
    g = lambda k, shp, fan: jax.random.normal(k, shp) * jnp.sqrt(1.0 / fan)
    p = {"emb_w": g(ks[0], (P_LEN, D_M), P_LEN), "emb_b": jnp.zeros(D_M), "pos": 0.02 * jax.random.normal(ks[1], (N_PATCH, D_M)),
         "head_w": g(ks[2], (N_PATCH * D_M, H_OUT), N_PATCH * D_M) * 0.5, "head_b": jnp.zeros(H_OUT), "layers": []}
    for i in range(N_LAY):
        k = ks[4 + 6 * i: 10 + 6 * i]
        p["layers"].append({"wq": g(k[0], (D_M, D_M), D_M), "wk": g(k[1], (D_M, D_M), D_M), "wv": g(k[2], (D_M, D_M), D_M), "wo": g(k[3], (D_M, D_M), D_M),
                            "w1": g(k[4], (D_M, D_FF), D_M), "b1": jnp.zeros(D_FF), "w2": g(k[5], (D_FF, D_M), D_FF), "b2": jnp.zeros(D_M),
                            "ln1": jnp.ones(D_M), "ln1b": jnp.zeros(D_M), "ln2": jnp.ones(D_M), "ln2b": jnp.zeros(D_M)})
    return p


def _ln(x, g, b):
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + 1e-5) * g + b


def apply_patchtst(p, x):
    mu = x.mean(1, keepdims=True); sd = x.std(1, keepdims=True) + 1e-5
    xn = (x - mu) / sd                                           # RevIN (no affine)
    xp = jnp.concatenate([xn, jnp.repeat(xn[:, -1:], P_STR, 1)], 1)
    idx = np.arange(N_PATCH)[:, None] * P_STR + np.arange(P_LEN)[None]
    h = xp[:, idx] @ p["emb_w"] + p["emb_b"] + p["pos"]          # (N, P, D)
    N = h.shape[0]; dh = D_M // N_HEAD
    for l in p["layers"]:
        a = _ln(h, l["ln1"], l["ln1b"])
        q = (a @ l["wq"]).reshape(N, N_PATCH, N_HEAD, dh); k = (a @ l["wk"]).reshape(N, N_PATCH, N_HEAD, dh); v = (a @ l["wv"]).reshape(N, N_PATCH, N_HEAD, dh)
        att = jax.nn.softmax(jnp.einsum("nphd,nqhd->nhpq", q, k) / jnp.sqrt(dh), -1)
        h = h + jnp.einsum("nhpq,nqhd->nphd", att, v).reshape(N, N_PATCH, D_M) @ l["wo"]
        a = _ln(h, l["ln2"], l["ln2b"])
        h = h + jax.nn.gelu(a @ l["w1"] + l["b1"]) @ l["w2"] + l["b2"]
    out = h.reshape(N, -1) @ p["head_w"] + p["head_b"]
    return out * sd + mu


MODELS = {"dlinear": (init_dlinear, apply_dlinear), "mlp": (init_mlp, apply_mlp), "patchtst": (init_patchtst, apply_patchtst)}

# [lib 04] baseline losses (simplified)
# ----------------------------------------------------------------------------
# losses.  pred, y: (B, C, H);  x: (B, C, L)
# ----------------------------------------------------------------------------
def mse_loss(lp, pred, y, x, aux):
    return jnp.mean((pred - y) ** 2)


def fredf_loss(lp, pred, y, x, aux, alpha=0.8):
    # l1 distance in the (orthonormal) Fourier domain fused with MSE, as in FreDF
    r = y - pred
    freq = jnp.mean(jnp.abs(jnp.fft.rfft(r, axis=-1, norm="ortho")))
    return alpha * freq + (1 - alpha) * jnp.mean(r ** 2)


def timeo1_loss(lp, pred, y, x, aux, alpha=0.8):
    # l1 alignment of the K leading SVD components of the (standardised) training labels + MSE
    r = y - pred
    proj = jnp.einsum("bch,hk->bck", r, aux["Vk"])
    return alpha * jnp.mean(jnp.abs(proj)) + (1 - alpha) * jnp.mean(r ** 2)


def _sqrtm_psd(S):
    w, V = jnp.linalg.eigh(S)
    return (V * jnp.sqrt(jnp.clip(w, 1e-8))) @ V.T


def distdf_loss(lp, pred, y, x, aux, gamma=0.1):
    # Gaussian (Bures-Wasserstein) discrepancy between joint [history, forecast] and [history, label]
    B, C, H = y.shape
    xf = x.reshape(B * C, -1)
    a = jnp.concatenate([xf, y.reshape(B * C, H)], 1)          # label joint
    b = jnp.concatenate([xf, pred.reshape(B * C, H)], 1)       # forecast joint
    d = a.shape[1]
    ma, mb = a.mean(0), b.mean(0)
    Sa = jnp.cov(a.T) + 1e-3 * jnp.eye(d)
    Sb = jnp.cov(b.T) + 1e-3 * jnp.eye(d)
    Sa_h = jax.lax.stop_gradient(_sqrtm_psd(jax.lax.stop_gradient(Sa)))
    M = Sa_h @ Sb @ Sa_h
    ev = jnp.clip(jnp.linalg.eigvalsh((M + M.T) / 2), 0.0)
    bw = jnp.sum((ma - mb) ** 2) + jnp.trace(Sa) + jnp.trace(Sb) - 2 * jnp.sum(jnp.sqrt(ev + 1e-8))
    return gamma * bw / d + (1 - gamma) * jnp.mean((pred - y) ** 2)

# [lib 05] proposed WST loss (full Cholesky) and its Gaussian version
# --- proposed: learned residual covariance (whitened) Gaussian / Student-t NLL ------------------
def init_wst(C, H=H_OUT, nu0=10.0):
    a0 = float(np.log(np.expm1(1.0 - 1e-3)))                    # softplus(a0)+1e-3 = 1  -> L = I
    eta0 = float(np.log(np.expm1(nu0 - 2.05)))
    return {"A": jnp.zeros((C, H, H)), "a": jnp.full((C, H), a0), "eta": jnp.array(eta0)}


def chol_factor(lp, mode="full"):
    H = lp["a"].shape[-1]
    low = jnp.tril(lp["A"], -1)
    d = jax.nn.softplus(lp["a"]) + 1e-3
    if mode in ("diag", "iso"):                                  # ablations: drop off-diagonal covariance
        low = jnp.zeros_like(low)
    if mode == "iso":                                            # one shared scale
        d = jnp.broadcast_to(d.mean(), d.shape)
    return low + d[..., :, None] * jnp.eye(H), d


def whiten(lp, r, mode="full"):                                 # r (B, C, H) -> z (B, C, H)
    Lm, d = chol_factor(lp, mode)
    H = Lm.shape[-1]
    if H > 200:                                                  # long horizons: solve against r instead of forming L^-1
        z = jax.vmap(lambda m, rc: solve_triangular(m, rc.T, lower=True).T, in_axes=(0, 1), out_axes=1)(Lm, r)
        return z, d
    Linv = jax.vmap(lambda m: solve_triangular(m, jnp.eye(H), lower=True))(Lm)
    return jnp.einsum("cij,bcj->bci", Linv, r), d


def wgauss_loss(lp, pred, y, x, aux):
    z, d = whiten(lp, y - pred)
    H = z.shape[-1]
    nll = 0.5 * jnp.sum(z ** 2, -1) + jnp.sum(jnp.log(d), -1)[None]
    return jnp.mean(nll) / H


def wst_loss(lp, pred, y, x, aux, mode="full"):
    z, d = whiten(lp, y - pred, mode)
    H = z.shape[-1]
    nu = 2.05 + jax.nn.softplus(lp["eta"])
    q = jnp.sum(z ** 2, -1)
    nll = (0.5 * (nu + H) * jnp.log1p(q / nu) + jnp.sum(jnp.log(d), -1)[None]
           + gammaln(nu / 2) - gammaln((nu + H) / 2) + 0.5 * H * jnp.log(nu))
    return jnp.mean(nll) / H

# [lib 06] WST-S: spectral covariance
# --- improvement 1: spectral (circulant, Whittle-form) covariance -------------------------------
def init_spec(C, H=H_OUT, nu0=10.0):
    nf = H // 2 + 1
    l0 = float(np.log(np.expm1(1.0 - 1e-2)))                    # softplus(l0)+1e-2 = 1 -> Sigma = I
    return {"lam": jnp.full((C, nf), l0), "eta": jnp.array(float(np.log(np.expm1(nu0 - 2.05))))}


def spec_terms(lp, r):
    H = r.shape[-1]
    R = jnp.fft.rfft(r, axis=-1, norm="ortho")                  # (B, C, H/2+1)
    lam = jax.nn.softplus(lp["lam"]) + 1e-2                     # eigenvalues of the circulant Sigma
    w = jnp.full(lam.shape[-1], 2.0).at[0].set(1.0).at[-1].set(1.0)   # multiplicity of each frequency
    q = jnp.sum(w * (jnp.abs(R) ** 2) / lam, -1)                # ||z||^2 = r^T Sigma^-1 r   (B, C)
    half_logdet = 0.5 * jnp.sum(w * jnp.log(lam), -1)           # = sum_i log L_ii           (C,)
    return q, half_logdet, lam


def _t_nll(q, half_logdet, nu, H):
    return (0.5 * (nu + H) * jnp.log1p(q / nu) + half_logdet[None]
            + gammaln(nu / 2) - gammaln((nu + H) / 2) + 0.5 * H * jnp.log(nu))


def wst_spec_loss(lp, pred, y, x, aux, smooth=0.0):
    r = y - pred
    H = r.shape[-1]
    q, hld, lam = spec_terms(lp, r)
    nu = 2.05 + jax.nn.softplus(lp["eta"])
    loss = jnp.mean(_t_nll(q, hld, nu, H)) / H
    if smooth > 0:                                               # improvement 4: smooth spectral density prior
        u = jnp.log(lam)
        loss = loss + smooth * jnp.mean((u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) ** 2)
    return loss


def wst_spec_s_loss(lp, pred, y, x, aux):
    return wst_spec_loss(lp, pred, y, x, aux, smooth=0.1)

# [lib 07] regularised and diagonal/isotropic variants
# --- improvement 4: regularised full covariance (shrink off-diagonals, raise diagonal floor) ------
def _reg_whiten(lp, r, floor=0.05):
    H = lp["a"].shape[-1]
    low = jnp.tril(lp["A"], -1)
    d = jax.nn.softplus(lp["a"]) + floor
    Lm = low + d[..., :, None] * jnp.eye(H)
    Linv = jax.vmap(lambda m: solve_triangular(m, jnp.eye(H), lower=True))(Lm)
    return jnp.einsum("cij,bcj->bci", Linv, r), d, low


def wst_reg_loss(lp, pred, y, x, aux, mu=1e-3):
    z, d, low = _reg_whiten(lp, y - pred)
    H = z.shape[-1]
    nu = 2.05 + jax.nn.softplus(lp["eta"])
    q = jnp.sum(z ** 2, -1)
    nll = _t_nll(q, jnp.sum(jnp.log(d), -1), nu, H)
    return jnp.mean(nll) / H + mu * jnp.mean(jnp.sum(low ** 2, (-1, -2)))


def wgauss_reg_loss(lp, pred, y, x, aux, mu=1e-3):
    z, d, low = _reg_whiten(lp, y - pred)
    H = z.shape[-1]
    nll = 0.5 * jnp.sum(z ** 2, -1) + jnp.sum(jnp.log(d), -1)[None]
    return jnp.mean(nll) / H + mu * jnp.mean(jnp.sum(low ** 2, (-1, -2)))


def wst_diag_loss(lp, pred, y, x, aux):
    return wst_loss(lp, pred, y, x, aux, "diag")


def wst_iso_loss(lp, pred, y, x, aux):
    return wst_loss(lp, pred, y, x, aux, "iso")

# [lib 08] WST-AR(p): exact AR whitening
# --- idea 5 (new): exact AR(p) innovations whitening with PACF (Levinson-Durbin) parameterisation ----
def init_ar(C, p=8, H=H_OUT, nu0=10.0):
    v0 = float(np.log(np.expm1(1.0 - 1e-3)))                     # softplus(v0)+1e-3 = 1  -> Sigma = I at init
    return {"th": jnp.zeros((C, p)), "g": jnp.full((C,), v0), "eta": jnp.array(float(np.log(np.expm1(nu0 - 2.05))))}


def ar_factors(lp, H=H_OUT):
    """kappa_j = 0.999 tanh(theta_j) in (-1,1) are the partial autocorrelations of a stationary AR(p) process.
    Levinson-Durbin gives the order-m predictors phi^{(m)} and prediction variances v_m = v_0 prod_{j<=m}(1-kappa_j^2).
    Returns Linv (C,H,H) with z = Linv r the normalised innovations, and half_logdet (C,) = 0.5 log|Sigma|."""
    kap = 0.999 * jnp.tanh(lp["th"])                             # (C,p)
    C, p = kap.shape
    v0 = jax.nn.softplus(lp["g"]) + 1e-3                          # marginal variance
    phi = [jnp.zeros((C, p))]                                    # phi[m][:, j-1] = phi^{(m)}_j (zero for j>m)
    v = [v0]
    for m in range(1, p + 1):
        prev = phi[m - 1]
        cur = jnp.zeros((C, p))
        if m > 1:
            cur = cur.at[:, :m - 1].set(prev[:, :m - 1] - kap[:, m - 1:m] * prev[:, :m - 1][:, ::-1])
        cur = cur.at[:, m - 1].set(kap[:, m - 1])
        phi.append(cur)
        v.append(v[-1] * (1.0 - kap[:, m - 1] ** 2))
    Phi = jnp.stack(phi, 1)                                       # (C, p+1, p)
    V = jnp.stack(v, 1)                                           # (C, p+1)
    t = np.arange(H); m_t = np.minimum(t, p)                      # order of the predictor used at step t
    Linv = jnp.broadcast_to(jnp.eye(H), (C, H, H))
    for j in range(1, p + 1):
        rows = t[j:]; Linv = Linv.at[:, rows, rows - j].add(-Phi[:, m_t[rows], j - 1])
    Vt = V[:, m_t]                                                # (C,H)
    Linv = Linv / jnp.sqrt(Vt)[:, :, None]
    return Linv, 0.5 * jnp.sum(jnp.log(Vt), -1)


def ar_coeffs(lp, H=H_OUT):
    """Same quantities as ar_factors but without the dense HxH matrix: coef (p, C, H) with coef[j-1][:, t] = phi^{(m_t)}_j
    (zero for t < j) and Vt (C, H). Used for long horizons: z_t = (r_t - sum_j coef_j,t r_{t-j}) / sqrt(Vt)."""
    kap = 0.999 * jnp.tanh(lp["th"]); C, p = kap.shape
    v0 = jax.nn.softplus(lp["g"]) + 1e-3
    phi = [jnp.zeros((C, p))]; v = [v0]
    for m in range(1, p + 1):
        prev = phi[m - 1]; cur = jnp.zeros((C, p))
        if m > 1: cur = cur.at[:, :m - 1].set(prev[:, :m - 1] - kap[:, m - 1:m] * prev[:, :m - 1][:, ::-1])
        cur = cur.at[:, m - 1].set(kap[:, m - 1]); phi.append(cur); v.append(v[-1] * (1.0 - kap[:, m - 1] ** 2))
    Phi = jnp.stack(phi, 1); V = jnp.stack(v, 1)
    t = np.arange(H); m_t = np.minimum(t, p)
    coef = jnp.stack([Phi[:, m_t, j - 1] * (t >= j) for j in range(1, p + 1)])        # (p, C, H)
    return coef, V[:, m_t]


def ar_whiten(lp, r):
    coef, Vt = ar_coeffs(lp, r.shape[-1]); z = r
    for j in range(1, coef.shape[0] + 1):
        z = z - coef[j - 1][None] * jnp.pad(r, ((0, 0), (0, 0), (j, 0)))[..., :-j]
    return z / jnp.sqrt(Vt)[None], 0.5 * jnp.sum(jnp.log(Vt), -1)


def ar_t_loss(lp, pred, y, x, aux):
    if H_OUT > 200:
        z, hld = ar_whiten(lp, y - pred)
        H = z.shape[-1]; nu = 2.05 + jax.nn.softplus(lp["eta"])
        return jnp.mean(_t_nll(jnp.sum(z ** 2, -1), hld, nu, H)) / H
    Linv, hld = ar_factors(lp)
    z = jnp.einsum("cij,bcj->bci", Linv, y - pred)
    H = z.shape[-1]; nu = 2.05 + jax.nn.softplus(lp["eta"])
    return jnp.mean(_t_nll(jnp.sum(z ** 2, -1), hld, nu, H)) / H


def ar_g_loss(lp, pred, y, x, aux):
    Linv, hld = ar_factors(lp)
    z = jnp.einsum("cij,bcj->bci", Linv, y - pred)
    return jnp.mean(0.5 * jnp.sum(z ** 2, -1) + hld[None]) / z.shape[-1]


def _ar_init(p):
    return lambda C: init_ar(C, p)

# [lib 09] ETTm1 variants and loss registry
# --- variants for the ETTm1 study: nu floor (less heavy-tailed) and an MSE anchor ------------------
def _make_t_loss(kind, nu_min=2.05, mse_w=0.0):
    def loss(lp, pred, y, x, aux):
        r = y - pred
        if kind == "ar":
            Linv, hld = ar_factors(lp); z = jnp.einsum("cij,bcj->bci", Linv, r)
        else:
            z, d = whiten(lp, r); hld = jnp.sum(jnp.log(d), -1)
        H = z.shape[-1]; nu = nu_min + jax.nn.softplus(lp["eta"])
        out = jnp.mean(_t_nll(jnp.sum(z ** 2, -1), hld, nu, H)) / H
        return out + mse_w * jnp.mean(r ** 2)
    return loss

LOSSES = {"wst_nu10": _make_t_loss("full", 10.0), "ar_t2_nu10": _make_t_loss("ar", 10.0), "wst_mse1": _make_t_loss("full", 2.05, 1.0), "ar_t2_mse1": _make_t_loss("ar", 2.05, 1.0), "ar_t2_mse03": _make_t_loss("ar", 2.05, 0.3), "ar_t": ar_t_loss, "ar_t2": ar_t_loss, "ar_t4": ar_t_loss, "ar_t16": ar_t_loss, "ar_g": ar_g_loss, "wst_spec": wst_spec_loss, "wst_spec_s": wst_spec_s_loss, "wst_reg": wst_reg_loss,
          "wgauss_reg": wgauss_reg_loss, "wst_diag": wst_diag_loss, "wst_iso": wst_iso_loss, "mse": mse_loss, "fredf": fredf_loss, "timeo1": timeo1_loss, "distdf": distdf_loss,
          "wgauss": wgauss_loss, "wst": wst_loss}
LEARNED = {"wst_nu10", "ar_t2_nu10", "wst_mse1", "ar_t2_mse1", "ar_t2_mse03", "ar_t", "ar_t2", "ar_t4", "ar_t16", "ar_g", "wgauss", "wst", "wst_diag", "wst_iso", "wst_spec", "wst_spec_s", "wst_reg", "wgauss_reg"}
LOSS_INIT = {"ar_t2_nu10": _ar_init(2), "ar_t2_mse1": _ar_init(2), "ar_t2_mse03": _ar_init(2), "wst_spec": init_spec, "wst_spec_s": init_spec, "ar_t": _ar_init(8), "ar_g": _ar_init(8), "ar_t2": _ar_init(2), "ar_t4": _ar_init(4), "ar_t16": _ar_init(16)}

# [lib 10] official base-paper losses (ported to JAX)
# ----------------------------------------------------------------------------
# Faithful re-implementations of the OFFICIAL losses (Master-PLC/FreDF, Time-o1, DistDF repos),
# ported from PyTorch to JAX. Hyper-parameters follow the authors' ETTh1, H=96 scripts.
# ----------------------------------------------------------------------------
def fredf_off_loss(lp, pred, y, x, aux, rec=0.2, auxi=0.8):
    # official: rec*MSE + auxi*mean|rfft(pred)-rfft(y)| (complex difference, default 'backward' FFT norm, module first)
    d = pred - y
    return rec * jnp.mean(d ** 2) + auxi * jnp.mean(jnp.abs(jnp.fft.rfft(d, axis=-1)))


def timeo1_off_loss(lp, pred, y, x, aux, rec=0.2, auxi=0.8):
    # official (auxi_type=pca, pca_dim=T, reinit=1, rank_ratio=1.0, chan_indep=0): per-step standardised labels,
    # PCA components per channel averaged over channels; loss = rec*MSE + auxi*mean|P(pred_std)-P(y_std)|
    d = (pred - y) / aux["sd"][None]
    proj = jnp.einsum("bch,rh->bcr", d, aux["Vc"])
    return rec * jnp.mean((pred - y) ** 2) + auxi * jnp.mean(jnp.abs(proj))


def distdf_off_loss(lp, pred, y, x, aux, alpha=0.005, var_w=0.002, mean_w=1.0, reg=0.005, eps=1e-9):
    # official (distance=wasserstein_empirical_per_dim, ot_type=upper_bound, joint_forecast=1): per channel, joint
    # [history, forecast] vs [history, label]; batch mean/cov; sqrt(mean_w*|dm|^2 + var_w*(trCs+trCt-2 sqrt(tr(CsCt))))
    xs = jnp.concatenate([x, pred], -1)                      # (B, C, S+P)
    xt = jnp.concatenate([x, y], -1)
    B = xs.shape[0]
    ms, mt = xs.mean(0), xt.mean(0)                          # (C, T)
    xs_c, xt_c = xs - ms, xt - mt
    T = xs.shape[-1]
    Cs = jnp.einsum("bct,bcs->cts", xs_c, xs_c) / B + reg * jnp.eye(T)
    Ct = jnp.einsum("bct,bcs->cts", xt_c, xt_c) / B + reg * jnp.eye(T)
    nd = jnp.sum((ms - mt) ** 2, -1)
    trs = jnp.trace(Cs, axis1=-2, axis2=-1); trt = jnp.trace(Ct, axis1=-2, axis2=-1)
    trcc = jnp.sum(Cs * jnp.swapaxes(Ct, -1, -2), (-2, -1))  # tr(Cs Ct)
    Bt = trs + trt - 2 * jnp.sqrt(jnp.clip(trcc, eps))
    W = jnp.sqrt(jnp.clip(mean_w * nd + var_w * Bt, eps))
    return (1 - alpha) * jnp.mean((pred - y) ** 2) + alpha * jnp.mean(W)


LOSSES.update({"fredf_off": fredf_off_loss, "timeo1_off": timeo1_off_loss, "distdf_off": distdf_off_loss})
from functools import partial as _partial
for _a in (0.2, 0.5, 0.8, 1.0):                                   # fair-tuning grids (weight of the auxiliary term)
    LOSSES[f"fredf_off_a{_a}"] = _partial(fredf_off_loss, rec=1 - _a, auxi=_a)
    LOSSES[f"timeo1_off_a{_a}"] = _partial(timeo1_off_loss, rec=1 - _a, auxi=_a)
for _a in (0.005, 0.05, 0.2, 0.5):
    LOSSES[f"distdf_off_a{_a}"] = _partial(distdf_off_loss, alpha=_a)

# [lib 11] ablation factory
# ----------------------------------------------------------------------------
# Ablation factory: one switch per component of the WST family.
#   cov  : "iso" | "diag" | "full" | "spec" | "ar<p>"      (covariance structure of the horizon error)
#   lik  : "t" (multivariate Student-t) | "gauss"            (likelihood)
#   nu   : None = learned (2.05 + softplus(eta)) | float = fixed degrees of freedom
#   logdet: False drops the 0.5 log|Sigma| term (Theorem 4c predicts degenerate scaling)
# ----------------------------------------------------------------------------
def _abl_terms(lp, r, cov):
    if cov == "spec":
        q, hld, _ = spec_terms(lp, r); return q, hld
    if cov.startswith("ar"):
        Linv, hld = ar_factors(lp); z = jnp.einsum("cij,bcj->bci", Linv, r); return jnp.sum(z ** 2, -1), hld
    z, d = whiten(lp, r, cov); return jnp.sum(z ** 2, -1), jnp.sum(jnp.log(d), -1)


def make_abl(cov="full", lik="t", nu=None, logdet=True):
    def loss(lp, pred, y, x, aux):
        r = y - pred; H = r.shape[-1]
        q, hld = _abl_terms(lp, r, cov)
        hld = hld if logdet else jnp.zeros_like(hld)
        if lik == "gauss":
            return jnp.mean(0.5 * q + hld[None]) / H
        v = (2.05 + jax.nn.softplus(lp["eta"])) if nu is None else jnp.asarray(float(nu))
        return jnp.mean(_t_nll(q, hld, v, H)) / H
    return loss


def _abl_init(cov):
    if cov == "spec": return init_spec
    if cov.startswith("ar"): return _ar_init(int(cov[2:]))
    return init_wst


ABL = {  # name: (cov, lik, nu, logdet)
    "abl_g_iso": ("iso", "gauss", None, True), "abl_g_diag": ("diag", "gauss", None, True), "abl_g_spec": ("spec", "gauss", None, True),
    "abl_g_ar2": ("ar2", "gauss", None, True), "abl_t_ar1": ("ar1", "t", None, True),
    "abl_t_full_nu3": ("full", "t", 3.0, True), "abl_t_full_nu10": ("full", "t", 10.0, True), "abl_t_full_nu30": ("full", "t", 30.0, True),
    "abl_t_full_nold": ("full", "t", None, False), "abl_t_ar2_nold": ("ar2", "t", None, False), "abl_t_spec_nold": ("spec", "t", None, False),
}
for _n, (_c, _l, _v, _d) in ABL.items():
    LOSSES[_n] = make_abl(_c, _l, _v, _d); LEARNED.add(_n); LOSS_INIT[_n] = _abl_init(_c)
COV_OF = {"wst": "full", "wgauss": "full", "wst_diag": "diag", "wst_iso": "iso", "wst_spec": "spec", "ar_t2": "ar2", "ar_t4": "ar4", "ar_t": "ar8", "ar_t16": "ar16",
          **{n: v[0] for n, v in ABL.items()}}

# [lib 12] training loop
# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------
def make_aux(loss_name, ytr, K=48):
    if loss_name.startswith("timeo1_off"):
        from sklearn.decomposition import PCA
        comps, sds = [], []
        for c in range(ytr.shape[1]):
            Y = ytr[:, c, :].astype(np.float64)
            sd = Y.std(0); sd = np.where(sd < 1e-12, 1.0, sd)
            Yz = (Y - Y.mean(0)) / sd
            comps.append(PCA(n_components=H_OUT).fit(Yz).components_)
            sds.append(sd)
        return {"Vc": jnp.asarray(np.mean(comps, 0), dtype=jnp.float32), "sd": jnp.asarray(np.stack(sds), dtype=jnp.float32)}
    if loss_name != "timeo1":
        return {}
    Y = ytr.reshape(-1, H_OUT)
    Yz = (Y - Y.mean(0)) / (Y.std(0) + 1e-8)
    _, _, Vt = np.linalg.svd(Yz, full_matrices=False)
    return {"Vk": jnp.asarray(Vt[:K].T, dtype=jnp.float32)}


def run(dataset_data, model_name, loss_name, seed, contam_p=0.0, contam_amp=3.0,
        epochs=15, patience=3, bs=32, lr=1e-3, lr_loss=3e-3, verbose=False, return_artifacts=False, select="val", cosine=False, track_test=False, warmup=0, contam_kind="gauss", mse_warm=0, mse_cool=0):
    init_fn, apply_fn = MODELS[model_name]
    xtr, ytr = dataset_data["train"]
    rng = np.random.RandomState(seed)
    ytr_c = contaminate(ytr, contam_p, contam_amp, np.random.RandomState(1000 + seed), contam_kind)
    C = xtr.shape[1]
    aux = make_aux(loss_name, ytr_c)
    key = jax.random.PRNGKey(seed)
    params = {"m": init_fn(key), "l": LOSS_INIT.get(loss_name, init_wst)(C) if loss_name in LEARNED else {}}
    params = jax.tree.map(lambda a: jnp.array(np.asarray(a), dtype=jnp.float32), params)   # strong float32 types: avoids a hidden re-compilation after the first update
    labels = {"m": jax.tree.map(lambda _: "m", params["m"]), "l": jax.tree.map(lambda _: "l", params["l"])}
    steps = epochs * (len(xtr) // bs)
    sm = optax.cosine_decay_schedule(lr, steps) if cosine else lr
    if warmup > 0:                                              # network frozen for `warmup` steps: loss parameters (Sigma, nu) calibrate first
        sm = (lambda s_, base=sm: jnp.where(s_ < warmup, 0.0, base(s_) if callable(base) else base))
    sl = optax.cosine_decay_schedule(lr_loss, steps) if cosine else lr_loss
    opt = optax.multi_transform({"m": optax.adam(sm), "l": optax.adam(sl)}, labels)
    ost = opt.init(params)
    loss_fn = LOSSES[loss_name]

    def fwd(mp, x):
        B, C_, L_ = x.shape
        return apply_fn(mp, x.reshape(B * C_, L_)).reshape(B, C_, H_OUT)

    @jax.jit
    def step(params, ost, x, y):
        def f(p):
            return loss_fn(p["l"], fwd(p["m"], x), y, x, aux)
        l, g = jax.value_and_grad(f)(params)
        up, ost = opt.update(g, ost, params)
        return optax.apply_updates(params, up), ost, l

    @jax.jit
    def step_mse(params, ost, x, y):                 # warm start: network trained with MSE, loss parameters receive no gradient
        def f(p):
            return jnp.mean((fwd(p["m"], x) - y) ** 2)
        l, g = jax.value_and_grad(f)(params)
        up, ost = opt.update(g, ost, params)
        return optax.apply_updates(params, up), ost, l

    @jax.jit
    def predict(mp, x):
        return fwd(mp, x)

    def evaluate(mp, split):
        x, y = dataset_data[split]
        se = ae = 0.0
        for i in range(0, len(x), 512):
            p = np.asarray(predict(mp, x[i:i + 512]))
            d = p - y[i:i + 512]
            se += float((d ** 2).sum()); ae += float(np.abs(d).sum())
        n = y.size
        return se / n, ae / n

    hist = {"train_loss": [], "val_mse": [], "val_mae": [], "nu": [], "test_mse": [], "test_mae": [], "hld": []}
    cov_kind = COV_OF.get(loss_name)
    best, best_p, bad = np.inf, params["m"], 0
    best_l = params["l"]
    t0 = time.time()
    n = len(xtr)
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot, cnt = 0.0, 0
        for i in range(0, n - bs + 1, bs):
            ix = perm[i:i + bs]
            params, ost, l = (step_mse if ep < mse_warm else step)(params, ost, xtr[ix], ytr_c[ix])
            tot += float(l); cnt += 1
        vm, va = evaluate(params["m"], "val")
        hist["train_loss"].append(tot / cnt); hist["val_mse"].append(vm); hist["val_mae"].append(va)
        if track_test:
            _tm, _ta = evaluate(params["m"], "test"); hist["test_mse"].append(_tm); hist["test_mae"].append(_ta)
        hist["nu"].append(float(jnp.mean(2.05 + jax.nn.softplus(params["l"]["eta"]))) if (loss_name.startswith(("wst", "ar_t")) or (loss_name in ABL and ABL[loss_name][1] == "t" and ABL[loss_name][2] is None)) and "eta" in params["l"] else None)
        if cov_kind is not None:                  # mean 0.5*log|Sigma| / H over channels (scale of the learned covariance)
            _, _hld = _abl_terms(params["l"], jnp.zeros((1, C, H_OUT)), cov_kind)
            hist["hld"].append(float(jnp.mean(_hld)) / H_OUT)
        if verbose:
            print(f"  ep{ep:02d} loss {tot/cnt:.4f} val_mse {vm:.4f} val_mae {va:.4f}")
        if vm < best - 1e-5:
            best, best_p, best_l, bad = vm, params["m"], params["l"], 0
        else:
            bad += 1
            if bad >= patience:
                break
    if mse_cool > 0 and select != "last":     # MSE cool-down: refit the network to the conditional mean, starting from the best WST model
        params = {"m": best_p, "l": best_l}
        for ce in range(mse_cool):
            perm = rng.permutation(n)
            for i in range(0, n - bs + 1, bs):
                ix = perm[i:i + bs]
                params, ost, l = step_mse(params, ost, xtr[ix], ytr_c[ix])
            vm, va = evaluate(params["m"], "val")
            hist["cool_val_mse"] = hist.get("cool_val_mse", []) + [vm]
            if vm < best - 1e-5:
                best, best_p = vm, params["m"]
    if select == "last":                      # fixed-budget control: use the final-epoch model
        best_p, best_l = params["m"], params["l"]
    tm, ta = evaluate(best_p, "test")
    res = {"dataset_model_loss": [model_name, loss_name], "seed": seed, "contam_p": contam_p,
           "test_mse": tm, "test_mae": ta, "best_val_mse": best, "epochs_run": len(hist["val_mse"]),
           "best_epoch": int(np.argmin(hist["val_mse"])), "time_s": time.time() - t0, "hist": hist}
    if return_artifacts:
        xte, yte = dataset_data["test"]
        pred = np.concatenate([np.asarray(predict(best_p, xte[i:i + 512])) for i in range(0, len(xte), 512)])
        art = {"resid": (yte - pred).astype(np.float32), "pred": pred.astype(np.float32), "lp": jax.device_get(best_l)}
        xva, yva = dataset_data["val"]
        art["resid_val"] = (yva - np.concatenate([np.asarray(predict(best_p, xva[i:i + 512])) for i in range(0, len(xva), 512)])).astype(np.float32)
        sub = np.arange(0, len(xtr), 4)
        art["resid_train"] = (ytr[sub] - np.concatenate([np.asarray(predict(best_p, xtr[sub][i:i + 512])) for i in range(0, len(sub), 512)])).astype(np.float32)
        if loss_name in LEARNED and "A" in best_l:
            z, _ = whiten(best_l, jnp.asarray(art["resid"]))
            art["white"] = np.asarray(z)
        return res, art
    return res

# [lib 13] upgrades: seasonal AR whitening (WST-SAR), fast banded whitening, RevIN backbones, structure-aware baselines
# ----------------------------------------------------------------------------
# (a) AR machinery directly from partial autocorrelations kappa (C, P)
# ----------------------------------------------------------------------------
def _rev_head(v, n):
    """first n entries of v (..., P) in reverse order, zeros elsewhere (n may be traced)."""
    P = v.shape[-1]
    rv = jnp.roll(jnp.flip(v, -1), n - P, axis=-1)
    return jnp.where(jnp.arange(P) < n, rv, 0.0)


def levinson_from_kappa(kap):
    """Durbin-Levinson: predictors of every order Phi (C, P+1, P) and variance ratios v_m / v_0 (C, P+1).
    Written with lax.scan (no unrolled loop), so long recursions (e.g. P = 26 for WST-SAR) compile fast."""
    C, P = kap.shape
    def body(carry, m):
        prev, ratio = carry
        k = jax.lax.dynamic_index_in_dim(kap, m - 1, axis=1, keepdims=False)            # (C,)
        cur = prev - k[:, None] * _rev_head(prev, m - 1)
        cur = jnp.where(jnp.arange(P) == m - 1, k[:, None], jnp.where(jnp.arange(P) < m - 1, cur, 0.0))
        ratio = ratio * (1.0 - k ** 2)
        return (cur, ratio), (cur, ratio)
    (_, _), (phis, ratios) = jax.lax.scan(body, (jnp.zeros((C, P)), jnp.ones((C,))), jnp.arange(1, P + 1))
    Phi = jnp.concatenate([jnp.zeros((C, 1, P)), jnp.transpose(phis, (1, 0, 2))], 1)
    ratio = jnp.concatenate([jnp.ones((C, 1)), ratios.T], 1)
    return Phi, ratio


def kappa_from_ar(a):
    """Step-down (inverse Levinson) recursion: AR coefficients a (C, P) of a stationary AR(P) -> its PACF kappa (C, P)."""
    C, P = a.shape
    def body(cur, m):
        k = jnp.clip(jax.lax.dynamic_index_in_dim(cur, m - 1, axis=1, keepdims=False), -0.9999, 0.9999)
        nxt = (cur + k[:, None] * _rev_head(cur, m - 1)) / (1.0 - k[:, None] ** 2)
        nxt = jnp.where(jnp.arange(P) < m - 1, nxt, 0.0)
        return nxt, k
    _, ks = jax.lax.scan(body, a, jnp.arange(P, 0, -1))
    return ks[::-1].T


def ar_white_fast(kap, v0, r):
    """Exact AR(P) innovations whitening as a banded filter (one gather, O(P*H)) instead of the dense H x H matrix.
    kap (C, P) partial autocorrelations, v0 (C,) marginal variance, r (B, C, H). Returns z (B, C, H), 0.5 log|Sigma| (C,)."""
    Phi, ratio = levinson_from_kappa(kap)
    C, P = kap.shape; H = r.shape[-1]
    t = np.arange(H); m_t = np.minimum(t, P)
    Vt = v0[:, None] * ratio[:, m_t]                                   # (C, H) prediction variances
    coef = Phi[:, m_t, :]                                              # (C, H, P): phi^{(m_t)}_j (zero for j > m_t)
    idx = t[:, None] + P - np.arange(1, P + 1)[None]                   # position of r_{t-j} in the left-padded series
    rp = jnp.pad(r, ((0, 0), (0, 0), (P, 0)))[..., idx]                # (B, C, H, P)
    z = r - jnp.sum(rp * coef[None], -1)
    return z / jnp.sqrt(Vt)[None], 0.5 * jnp.sum(jnp.log(Vt), -1)


def _t_or_gauss(z, hld, lp, gauss=False):
    H = z.shape[-1]; q = jnp.sum(z ** 2, -1)
    if gauss:
        return jnp.mean(0.5 * q + hld[None]) / H
    nu = 2.05 + jax.nn.softplus(lp["eta"])
    return jnp.mean(_t_nll(q, hld, nu, H)) / H


# fast version of WST-AR(p): identical value, much cheaper -> replaces the dense implementation for every ar_t* loss
def ar_t_fast_loss(lp, pred, y, x, aux):
    z, hld = ar_white_fast(0.999 * jnp.tanh(lp["th"]), jax.nn.softplus(lp["g"]) + 1e-3, y - pred)
    return _t_or_gauss(z, hld, lp)


# ----------------------------------------------------------------------------
# (b) WST-SAR: multiplicative seasonal AR  (1 - sum_j phi_j B^j)(1 - Phi_s B^s) r_t = e_t   (p + 2 parameters + nu)
#     stationary by construction (both factors are), exact whitening via its PACF (step-down) and the banded filter.
# ----------------------------------------------------------------------------
SEASON = 24                                                            # hourly data: daily cycle


def init_sar(C, p=2, H=H_OUT, nu0=10.0):
    v0 = float(np.log(np.expm1(1.0 - 1e-3)))
    return {"th": jnp.zeros((C, p)), "ths": jnp.zeros((C, 1)), "g": jnp.full((C,), v0), "eta": jnp.array(float(np.log(np.expm1(nu0 - 2.05))))}


def sar_ar_coeffs(lp, s=SEASON):
    """Full AR coefficients (C, p + s) of (1 - phi(B))(1 - Phi B^s)."""
    kap = 0.999 * jnp.tanh(lp["th"]); C, p = kap.shape
    phi = levinson_from_kappa(kap)[0][:, p, :]                         # (C, p) order-p AR coefficients from the PACF
    Phs = 0.999 * jnp.tanh(lp["ths"][:, 0])                            # (C,) seasonal coefficient in (-1, 1)
    a = jnp.zeros((C, p + s))
    a = a.at[:, :p].add(phi)                                           # lags 1..p
    a = a.at[:, s - 1].add(Phs)                                        # lag s
    a = a.at[:, s:s + p].add(-phi * Phs[:, None])                      # lags s+1..s+p
    return a


def sar_whiten(lp, r, s=SEASON):
    kap = kappa_from_ar(sar_ar_coeffs(lp, s))
    return ar_white_fast(kap, jax.nn.softplus(lp["g"]) + 1e-3, r)


def make_sar_loss(s=SEASON, gauss=False):
    def loss(lp, pred, y, x, aux):
        z, hld = sar_whiten(lp, y - pred, s)
        return _t_or_gauss(z, hld, lp, gauss)
    return loss


# ----------------------------------------------------------------------------
# (c) RevIN (Kim et al., ICLR 2022), non-affine: normalise every input window, de-normalise the forecast.
#     Removes level shifts between training and test periods (the cause of the failure cases).
# ----------------------------------------------------------------------------
def revin(apply_fn):
    def f(p, x):
        mu = x.mean(-1, keepdims=True); sd = jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)
        return apply_fn(p, (x - mu) / sd) * sd + mu
    return f


MODELS.update({"dlinear_revin": (init_dlinear, revin(apply_dlinear)), "mlp_revin": (init_mlp, revin(apply_mlp))})


# ----------------------------------------------------------------------------
# (d) structure-aware loss baselines (simplified re-implementations, not the official code)
#     PS loss (Kudrat et al., ICML 2025): MSE + patch-wise correlation, variance and mean terms (patch 24, equal weights).
#     DBLoss (Qiu et al., NeurIPS 2025): EMA trend/seasonal decomposition of forecast and label, losses on both parts.
# ----------------------------------------------------------------------------
def ps_loss(lp, pred, y, x, aux, patch=24, lam=0.5):
    B, C, H = y.shape; n = H // patch
    a = pred[..., :n * patch].reshape(B, C, n, patch); b = y[..., :n * patch].reshape(B, C, n, patch)
    am, bm = a.mean(-1), b.mean(-1); ac, bc = a - am[..., None], b - bm[..., None]
    asd, bsd = jnp.sqrt((ac ** 2).mean(-1) + 1e-5), jnp.sqrt((bc ** 2).mean(-1) + 1e-5)
    corr = (ac * bc).mean(-1) / (asd * bsd)
    ps = jnp.mean(1 - corr) + jnp.mean(jnp.abs(asd - bsd)) + jnp.mean(jnp.abs(am - bm))
    return jnp.mean((pred - y) ** 2) + lam * ps


_EMA_A = 0.2
_W_EMA = np.zeros((H_OUT, H_OUT), np.float32)                          # trend_t = a*y_t + (1-a)*trend_{t-1}, trend_0 = y_0
for _t in range(H_OUT):
    for _k in range(_t + 1):
        _W_EMA[_t, _k] = (1 - _EMA_A) ** _t if _k == 0 else _EMA_A * (1 - _EMA_A) ** (_t - _k)


def db_loss(lp, pred, y, x, aux, beta=0.5):
    W = jnp.asarray(_W_EMA[:y.shape[-1], :y.shape[-1]])
    tp, ty = pred @ W.T, y @ W.T                                       # trends
    sp, sy = pred - tp, y - ty                                         # seasonal parts
    return beta * jnp.mean((sp - sy) ** 2) + (1 - beta) * jnp.mean((tp - ty) ** 2)


# ----------------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------------
_dense_ar_t_loss = ar_t_loss                                           # kept for the equality check
for _n in ["ar_t", "ar_t2", "ar_t4", "ar_t16"]:
    LOSSES[_n] = ar_t_fast_loss
LOSSES.update({"wst_sar": make_sar_loss(), "wst_sar_g": make_sar_loss(gauss=True), "ps": ps_loss, "dbloss": db_loss})
LEARNED.update({"wst_sar", "wst_sar_g"})
LOSS_INIT.update({"wst_sar": init_sar, "wst_sar_g": init_sar})