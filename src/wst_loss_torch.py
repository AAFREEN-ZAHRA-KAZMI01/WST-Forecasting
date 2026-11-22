"""WST loss family in PyTorch (drop-in criterion for the Time-Series-Library and other PyTorch forecasters).

Exact negative log-likelihood of a multivariate Student-t model of the horizon residual r = y - y_hat, per channel,
with a learned AR(p) (WST-AR) or seasonal AR(p) x AR_s(1) (WST-SAR) scale matrix and learned degrees of freedom nu.
The value equals the JAX implementation of the paper (`ettlib.ar_t_fast_loss`, `make_sar_loss`).

Usage:
    crit = WSTLoss(n_channels=7, p=2, season=None)          # WST-AR(2);  season=24 -> WST-SAR
    optimizer.add_param_group({"params": crit.parameters(), "lr": 3e-3})
    loss = crit(pred, true)                                   # pred, true: [batch, horizon, channels]
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _inv_softplus(x):
    return math.log(math.expm1(x))


def levinson_from_kappa(kap):
    """kap (C, P) partial autocorrelations -> predictors of every order Phi (C, P+1, P) and v_m / v_0 ratios (C, P+1)."""
    C, P = kap.shape
    phis, ratios = [kap.new_zeros(C, P)], [kap.new_ones(C)]
    for m in range(1, P + 1):
        prev = phis[-1]
        cur = kap.new_zeros(C, P)
        if m > 1:
            cur[:, :m - 1] = prev[:, :m - 1] - kap[:, m - 1:m] * prev[:, :m - 1].flip(-1)
        cur[:, m - 1] = kap[:, m - 1]
        phis.append(cur)
        ratios.append(ratios[-1] * (1.0 - kap[:, m - 1] ** 2))
    return torch.stack(phis, 1), torch.stack(ratios, 1)


def kappa_from_ar(a):
    """Step-down recursion: AR coefficients a (C, P) of a stationary AR(P) -> PACF kappa (C, P)."""
    C, P = a.shape
    kap = [None] * P
    cur = a
    for m in range(P, 0, -1):
        k = cur[:, m - 1].clamp(-0.9999, 0.9999)
        kap[m - 1] = k
        if m > 1:
            head = cur[:, :m - 1]
            cur = (head + k[:, None] * head.flip(-1)) / (1.0 - k[:, None] ** 2)
    return torch.stack(kap, 1)


def ar_white(kap, v0, r):
    """Exact AR innovations whitening (banded). kap (C,P), v0 (C,), r (B,C,H) -> z (B,C,H), 0.5 log|Sigma| (C,)."""
    Phi, ratio = levinson_from_kappa(kap)
    C, P = kap.shape
    H = r.shape[-1]
    t = torch.arange(H, device=r.device)
    m_t = torch.clamp(t, max=P)
    Vt = v0[:, None] * ratio[:, m_t]                                  # (C, H)
    coef = Phi[:, m_t, :]                                             # (C, H, P)
    idx = t[:, None] + P - torch.arange(1, P + 1, device=r.device)[None]   # (H, P)
    rp = F.pad(r, (P, 0))[..., idx]                                   # (B, C, H, P)
    z = r - (rp * coef[None]).sum(-1)
    return z / Vt.sqrt()[None], 0.5 * Vt.log().sum(-1)


class WSTLoss(nn.Module):
    """Whitened Student-t loss with AR(p) (season=None) or seasonal AR (season=s) scale matrix."""

    def __init__(self, n_channels, p=2, season=None, nu0=10.0, gaussian=False):
        super().__init__()
        self.season, self.gaussian = season, gaussian
        self.th = nn.Parameter(torch.zeros(n_channels, p))              # PACF of the AR(p) part: kappa = 0.999 tanh(th)
        self.ths = nn.Parameter(torch.zeros(n_channels, 1)) if season else None   # seasonal coefficient 0.999 tanh(ths)
        self.g = nn.Parameter(torch.full((n_channels,), _inv_softplus(1.0 - 1e-3)))  # marginal variance softplus(g) + 1e-3
        self.eta = nn.Parameter(torch.tensor(_inv_softplus(nu0 - 2.05)))           # nu = 2.05 + softplus(eta)

    def kappa(self):
        kap = 0.999 * torch.tanh(self.th)
        if not self.season:
            return kap
        C, p = kap.shape
        phi = levinson_from_kappa(kap)[0][:, p, :]
        Ph = 0.999 * torch.tanh(self.ths[:, 0])
        a = kap.new_zeros(C, p + self.season)
        a[:, :p] = a[:, :p] + phi
        a[:, self.season - 1] = a[:, self.season - 1] + Ph
        a[:, self.season:self.season + p] = a[:, self.season:self.season + p] - phi * Ph[:, None]
        return kappa_from_ar(a)

    def nu(self):
        return 2.05 + F.softplus(self.eta)

    def forward(self, pred, true):
        r = (true - pred).permute(0, 2, 1)                             # [B, H, C] -> [B, C, H]
        z, hld = ar_white(self.kappa(), F.softplus(self.g) + 1e-3, r)
        H = r.shape[-1]
        q = (z ** 2).sum(-1)                                           # (B, C)
        if self.gaussian:
            return (0.5 * q + hld[None]).mean() / H
        nu = self.nu()
        nll = (0.5 * (nu + H) * torch.log1p(q / nu) + hld[None]
               + torch.lgamma(nu / 2) - torch.lgamma((nu + H) / 2) + 0.5 * H * torch.log(nu))
        return nll.mean() / H


class FreDFLoss(nn.Module):
    """Official FreDF objective (ICLR 2025): 0.2 * MSE + 0.8 * mean |rFFT(pred) - rFFT(true)| along the horizon."""

    def __init__(self, rec=0.2, auxi=0.8):
        super().__init__()
        self.rec, self.auxi = rec, auxi

    def forward(self, pred, true):
        return self.rec * F.mse_loss(pred, true) + self.auxi * (torch.fft.rfft(pred, dim=1) - torch.fft.rfft(true, dim=1)).abs().mean()
