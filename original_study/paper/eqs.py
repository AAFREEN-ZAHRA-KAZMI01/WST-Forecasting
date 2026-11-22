import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["mathtext.fontset"] = "stix"
EQ = {
 "e1": r"$\ell_{\mathrm{MSE}}(\hat{y},y)=\frac{1}{H}\,\|y-\hat{y}\|_2^2$",
 "e2": r"$\Sigma = LL^{\top},\qquad z = L^{-1}r,\qquad r = y-\hat{y}\in\mathbb{R}^{H}$",
 "e3": r"$\ell_{G}(r;L)=\frac{1}{H}\left[\frac{1}{2}\|z\|_2^2+\sum_{i=1}^{H}\log L_{ii}\right]$",
 "e4": r"$\ell_{T}(r;L,\nu)=\frac{1}{H}\left[\frac{\nu+H}{2}\log\!\left(1+\frac{\|z\|_2^2}{\nu}\right)+\sum_{i=1}^{H}\log L_{ii}+\log\Gamma\!\left(\frac{\nu}{2}\right)-\log\Gamma\!\left(\frac{\nu+H}{2}\right)+\frac{H}{2}\log\nu\right]$",
 "e5": r"$\|z\|_2^2=\sum_{k=0}^{H/2} w_k\,\frac{|R_k|^2}{\lambda_k},\qquad \frac{1}{2}\log|\Sigma|=\frac{1}{2}\sum_{k=0}^{H/2} w_k\log\lambda_k,\qquad R=\mathrm{rFFT}(r)$",
 "e6": r"$\varphi^{(m)}_m=\kappa_m,\quad \varphi^{(m)}_j=\varphi^{(m-1)}_j-\kappa_m\,\varphi^{(m-1)}_{m-j}\ (j<m),\quad v_m=v_{m-1}\,(1-\kappa_m^2)$",
 "e7": r"$z_t=\frac{r_t-\sum_{j=1}^{m_t}\varphi^{(m_t)}_j\,r_{t-j}}{\sqrt{v_{m_t}}},\qquad \frac{1}{2}\log|\Sigma|=\frac{1}{2}\sum_{t=1}^{H}\log v_{m_t},\qquad m_t=\min(t-1,p)$",
 "e8": r"$\nabla_z\rho_T(z)=\frac{(\nu+H)\,z}{\nu+\|z\|_2^2},\qquad \sup_{z}\|\nabla_z\rho_T(z)\|_2=\frac{\nu+H}{2\sqrt{\nu}}$",
 "e9": r"$\Sigma=\mathbb{E}\!\left[\frac{(\nu+H)\,rr^{\top}}{\nu+r^{\top}\Sigma^{-1}r}\right]$",
 "e10": r"$\beta(P_\varepsilon)=\beta_0+\varepsilon\,M^{-1}\psi(x_0,y_0;\beta_0)+O(\varepsilon^2),\qquad \psi=-J^{\top}L^{-\top}\nabla_z\rho_T(z)$",
 "e11": r"$\mathbb{E}\left[\mathrm{KL}\!\left(p_{\theta_0}\,\|\,p_{\hat{\theta}}\right)\right]=\frac{d}{2n}+o\!\left(\frac{1}{n}\right)$",
}
for k, t in EQ.items():
    fig = plt.figure(figsize=(0.1, 0.1)); fig.text(0, 0, t, fontsize=15)
    fig.savefig(f"eq/{k}.png", dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=True); plt.close(fig)
from PIL import Image
import json
json.dump({k: Image.open(f"eq/{k}.png").size for k in EQ}, open("eq/sizes.json", "w"))
print(json.load(open("eq/sizes.json")))
