# Theory in brief

Notation: residual $r=y-\hat y\in\mathbb R^H$, scale $\Sigma=LL^\top$ ($L$ lower-triangular, positive diagonal), whitened residual $z=L^{-1}r$, squared Mahalanobis distance $\delta=\|z\|^2=r^\top\Sigma^{-1}r$, degrees of freedom $\nu>2$.

## The loss

$$\ell_T=\frac1H\Big[\tfrac{\nu+H}{2}\log\Big(1+\tfrac{\|z\|^2}{\nu}\Big)+\sum_{i}\log L_{ii}+\log\Gamma\big(\tfrac\nu2\big)-\log\Gamma\big(\tfrac{\nu+H}{2}\big)+\tfrac H2\log\nu\Big]$$

Gaussian counterpart (WG): $\ell_G=\frac1H\big[\frac12\|z\|^2+\sum_i\log L_{ii}\big]$.

## Gradients

With $w(\delta)=\frac{\nu+H}{\nu+\delta}$:

$$\nabla_{\hat y}\ell_T=-\tfrac1H\,w(\delta)\,\Sigma^{-1}r,\qquad \nabla_\Sigma\ell_T=\tfrac1{2H}\big(\Sigma^{-1}-w(\delta)\Sigma^{-1}rr^\top\Sigma^{-1}\big).$$

## Results (proofs: Appendix A of the paper)

**Theorem 1 (exact likelihood, Gaussian limit).** $\ell_T=-\frac1H\log p(r)$ for $r\sim t_\nu(0,\Sigma)$ up to $\frac12\log\pi$; $r\mid s\sim\mathcal N(0,\Sigma/s)$, $s\sim\mathrm{Gamma}(\frac\nu2,\frac\nu2)$. As $\nu\to\infty$, $\ell_T-\ell_G$ tends to a constant independent of $z$.
*Sketch:* integrate the Gaussian scale mixture over $s$ (a Gamma integral); expand $\log(1+x)$ and use Stirling's formula for the limit.

**Theorem 2 (bounded, redescending gradient).** $\|\nabla_z\rho_T\|=\frac{(\nu+H)\|z\|}{\nu+\|z\|^2}\le\frac{\nu+H}{2\sqrt\nu}$, maximal at $\|z\|=\sqrt\nu$, and $\to0$ as $\|z\|\to\infty$; for the MSE it grows linearly.

**Theorem 3 (influence of contamination).** For $(1-\epsilon)P_0+\epsilon\delta_{(x_0,y_0)}$ and fixed $\Sigma$, $\frac{d\beta_\epsilon}{d\epsilon}\big|_0=M^{-1}J^\top L^{-\top}\nabla_z\rho_T(z_0)$: bounded and vanishing for gross outliers (local statement; the loss is non-convex).

**Theorem 4 (scale estimate).** (a) Stationary points satisfy $\Sigma=\mathbb E[w(\delta)rr^\top]$ (Fisher-consistent); (b) $\ell_T$ is majorised by a weighted least-squares loss with weights $w(\delta)$, so alternating updates are monotone; (c) without the log-determinant the loss decreases as $\Sigma$ grows and has no minimiser.

**Proposition 1 (exact AR whitening).** For a stationary AR($p$) process the Durbin–Levinson rows form the exact inverse Cholesky factor of $\mathrm{Cov}(r_1,\dots,r_H)$, including the first $p$ steps; $\Sigma^{-1}$ is $p$-banded. WST-AR($p$) is an exact restriction of WST.

**Proposition 2 (statistical cost).** For $d$ free covariance parameters and $n$ independent residual vectors, the expected KL excess is $d/(2n)+o(1/n)$: $d=4656$ (full, $H=96$) versus $d=3$ (AR(2)).

## Why warm start and cool-down?

If the lag-1 partial autocorrelation $\kappa_1\to1$, the AR innovations approach differences, $z_t\approx(r_t-r_{t-1})/\sqrt v$ for $t>1$, and a constant offset $c\mathbf 1$ of the forecast changes only $z_1$. The likelihood then constrains the forecast *level* weakly while the MSE metric penalises it fully. Training a few epochs with the MSE before (so that $\Sigma,\nu$ are fitted to sensible residuals) and after the likelihood phase (re-centring on the conditional mean), with every phase selected on validation MSE, removes this mismatch.
