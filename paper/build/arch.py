import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 120); ax.set_ylim(-1, 46); ax.axis("off")
def box(x, y, w, h, txt, fc="#f1f3f5", ec="#495057", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")
def arr(x1, y1, x2, y2, txt=None, c="#343a40", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=c, lw=1.3, ls=ls))
    if txt: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, txt, ha="center", fontsize=8, color=c)
box(1, 26, 14, 10, "input window\n$x\\in\\mathbb{R}^{L}$ (L = 96)\nper channel")
box(21, 26, 17, 10, "forecaster $f_\\beta$\nDLinear / MLP /\nPatchTST", fc="#e7f5ff", ec="#1c7ed6", bold=True)
box(44, 26, 13, 10, "forecast\n$\\hat y\\in\\mathbb{R}^{H}$")
box(44, 8, 13, 9, "label\n$y\\in\\mathbb{R}^{H}$")
box(62, 17, 13, 10, "residual\n$r = y-\\hat y$")
box(80, 31, 20, 13, "whitening $z=L^{-1}r$\n(a) full Cholesky $L$\n(b) spectral: rFFT, $\\lambda_k$\n(c) AR($p$): PACF $\\kappa$,\nDurbin–Levinson", fc="#fff4e6", ec="#e8590c", fs=8.3)
box(80, 3, 20, 13, "Student-t NLL\n$\\frac{\\nu+H}{2}\\log(1+\\frac{\\|z\\|^2}{\\nu})$\n$+\\frac{1}{2}\\log|\\Sigma|$ + const$(\\nu)$", fc="#fff4e6", ec="#e8590c", fs=8.3)
box(104, 17, 15, 10, "loss $\\ell_T$\n(per channel,\nmean over batch)", fc="#ffe3e3", ec="#c92a2a")
arr(15, 31, 21, 31); arr(38, 31, 44, 31); arr(57, 31, 66, 27.4); arr(57, 12.5, 66, 17)
arr(75, 24, 80, 36); arr(90, 31, 90, 16); ax.text(91, 23.5, "$\\|z\\|^2$, $\\log|\\Sigma|$", fontsize=8, ha="left"); arr(100, 9.5, 108, 17)
ax.text(108, 33, "learned jointly:\n$\\beta$ (network)\n$\\theta_\\Sigma$, $\\nu$ (loss)", fontsize=8.3, ha="center", color="#c92a2a")
ax.plot([111.5, 111.5, 29.5], [17, 0.6, 0.6], color="#c92a2a", lw=1.3, ls="--"); arr(29.5, 0.6, 29.5, 25.6, c="#c92a2a", ls="--")
ax.text(55, 1.6, "backpropagation: $\\nabla_\\beta\\ell_T$ (network) and $\\nabla_{\\theta_\\Sigma,\\nu}\\ell_T$ (loss parameters)", fontsize=8, color="#c92a2a", ha="center")
ax.text(29.5, 41, "Test time: only $f_\\beta$ is used (identical inference cost to MSE);\noptional predictive distribution $\\hat y + t_\\nu(0,\\Sigma)$ from the learned loss parameters", fontsize=8.3, ha="center", color="#1c7ed6")
plt.savefig("/home/claude/phase4/paper/figs/fig_architecture.pdf", bbox_inches="tight"); plt.savefig("/home/claude/phase4/paper/figs/fig_architecture.png", dpi=220, bbox_inches="tight")
