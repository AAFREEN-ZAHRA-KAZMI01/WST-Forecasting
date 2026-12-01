<div align="center">

# Whitened Student-*t* Losses with Structured Horizon Covariance for Robust Multi-Step Time-Series Forecasting

**WST · WST-S · WST-AR(*p*) · WST-SAR** — a likelihood-based training loss for direct multi-step forecasters

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/WST_Forecasting_Paper.pdf)
[![LaTeX](https://img.shields.io/badge/Overleaf-LaTeX%20source-47A141.svg)](paper/latex/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![JAX](https://img.shields.io/badge/JAX-main%20library-A100FF.svg)](src/ettlib.py)
[![PyTorch](https://img.shields.io/badge/PyTorch-TSLib%20port-EE4C2C.svg)](src/wst_loss_torch.py)
[![Runs](https://img.shields.io/badge/Kaggle%20runs-1%2C641-blue.svg)](results/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*Mathematical Foundations for AI — research project, FAST-NUCES Islamabad (MAI-1B), November 2026*

**Aafreen Zahra Kazmi** · **Minal Shahid** · **Anabiya Fatima**

</div>

<p align="center"><img src="figures/fig_architecture.png" width="88%" alt="WST training objective"></p>

> **TL;DR.** Training a forecaster with the MSE assumes that the *H* forecast errors are independent, equally scaled and Gaussian. Real errors are autocorrelated and heavy-tailed. **WST** replaces the MSE by the *exact* negative log-likelihood of a multivariate Student-*t* error model whose horizon covariance (full, spectral or AR(*p*) with only *p*+1 parameters per channel) and degrees of freedom are learned together with the network. With a two-epoch MSE warm start and cool-down it is the **best-ranked loss on an eight-dataset benchmark** and **across 84 settings of iTransformer, PatchTST, TimeMixer and DLinear** trained with the official Time-Series-Library scripts, it is **immune to heavy-tailed label noise**, and it gives a **calibrated predictive distribution** for free.

---

## 🔥 News

- **2026-11-22** — 🚀 Time-Series-Library study finished (347 GPU runs, 4 backbones, H ∈ {96, 192, 336, 720}); paper v2 with the large-scale results, corrected cost analysis and IEEE-layout Word version.
- **2026-11-21** — 🧪 Warm-start/cool-down protocol fixes the failure of the plain likelihood on 15-minute data (iTransformer ETTm1: +26 % → 0.0 %).
- **2026-11-20** — 📊 Full Kaggle re-execution of Notebook C (794 runs: main comparison, robustness, tuning, 8-dataset benchmark) and Notebook D (500-run ablation).
- **2026-11-17** — 📝 Phase-4 research paper (IEEE format) with complete proofs.
- **2026-11-10** — 🧮 Phase 2–3: theory (exact likelihood, bounded influence, exact AR whitening) and first implementation.
- **2026-11-08** — 📚 Phase 1: literature review of training objectives for multi-step forecasting. All reports are in [`docs/reports/`](docs/reports/).

---

## 📑 Table of Contents

- [0. Citation](#0--citation)
- [1. Why a new loss?](#1--why-a-new-loss)
- [2. Method](#2--method)
  - [2.1 The loss](#21-the-loss) · [2.2 Covariance structures](#22-covariance-structures) · [2.3 Training protocol (+WC)](#23-training-protocol-mse-warm-start-and-cool-down-wc) · [2.4 Theory](#24-theory)
- [3. Results](#3--results)
  - [3.1 Official base-paper losses](#31-against-the-official-base-paper-losses) · [3.2 Eight-dataset benchmark](#32-eight-dataset-benchmark-10-losses-revin) · [3.3 State-of-the-art backbones (TSLib)](#33-state-of-the-art-backbones-time-series-library) · [3.4 Robustness](#34-robustness-to-label-noise) · [3.5 Ablation](#35-ablation-what-matters) · [3.6 Cost](#36-training-cost)
- [4. Repository structure](#4--repository-structure)
- [5. Quick start](#5--quick-start)
- [6. Reproducing the paper](#6--reproducing-the-paper)
- [7. Experiment catalogue](#7--experiment-catalogue)
- [8. Related work](#8--related-work)
- [9. Limitations](#9-%EF%B8%8F-limitations-honest-notes)
- [10. Team, acknowledgements and license](#10--team-acknowledgements-and-license)

---

## 0. 📌 Citation

If you use the code, the results or the loss, please cite:

```bibtex
@techreport{kazmi2026wst,
  title       = {Whitened Student-$t$ Losses with Structured Horizon Covariance for Robust Multi-Step Time-Series Forecasting},
  author      = {Kazmi, Aafreen Zahra and {[Co-author 2]} and {[Co-author 3]}},
  institution = {FAST National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad},
  type        = {Research project, Mathematical Foundations for AI},
  year        = {2026},
  month       = nov
}
```

A machine-readable version is in [`CITATION.cff`](CITATION.cff).

---

## 1. 🧭 Why a new loss?

| Property of real forecast errors | What the MSE assumes | Consequence |
|---|---|---|
| **Correlated across the horizon** (lag-1 correlation > 0.8 on ETT) | independent steps | correlated errors are counted many times |
| **Heavy-tailed** (excess kurtosis ≈ 18 on ETTh2 train) | Gaussian | a few anomalous windows dominate the gradient |
| **Unknown, data-dependent scale** | fixed σ² | no predictive distribution |

Recent objectives — **FreDF** (ICLR 2025), **Time-o1** (NeurIPS 2025), **DistDF** (ICLR 2026) — decorrelate the labels with a fixed Fourier/PCA transform or match Gaussian moments. They are *not* likelihoods, need a tuned mixing weight and give no protection against outlying labels. The research gaps (G1–G5) and objectives (O1–O4) are stated in Section II-F of the [paper](paper/WST_Forecasting_Paper.pdf).

**Contributions**

1. 🧩 **The WST loss family** — exact multivariate Student-*t* NLL of the horizon residual with three learned covariance structures, including an AR(*p*) model with *p*+1 parameters per channel and a seasonal extension.
2. 📐 **Theory** — exact likelihood with the MSE as a limiting case, bounded and redescending influence, a Fisher-consistent scale estimate, and exact (not approximate) AR whitening; full proofs in Appendix A.
3. 🛠 **A protocol that keeps model selection aligned with the MSE metric** — two epochs of MSE before and after the likelihood phase; it removes the failure of the plain likelihood on near-unit-root (15-minute) data.
4. 📊 **A broad, paired, statistically tested evaluation** — faithful ports of the official base-paper losses, an eight-dataset benchmark with PS loss and DBLoss, four state-of-the-art backbones in the official Time-Series-Library, label contamination, probabilistic scores, two ablation studies, synthetic ground truth and honest failure cases.

---

## 2. 🧮 Method

### 2.1 The loss

For a channel with residual $r = y-\hat y \in \mathbb{R}^H$, scale $\Sigma = LL^\top$, whitened residual $z = L^{-1}r$ and degrees of freedom $\nu = 2.05+\mathrm{softplus}(\eta)$:

$$
\ell_T=\frac1H\Big[\tfrac{\nu+H}{2}\log\Big(1+\tfrac{\|z\|^2}{\nu}\Big)+\sum_{i=1}^{H}\log L_{ii}+\log\Gamma\big(\tfrac\nu2\big)-\log\Gamma\big(\tfrac{\nu+H}{2}\big)+\tfrac H2\log\nu\Big]
$$

Its gradient with respect to the forecast shows the two mechanisms — **whitening** by $\Sigma^{-1}$ and **re-weighting** of every window by $w(\delta)=(\nu+H)/(\nu+\delta)$, $\delta=\|z\|^2$:

$$
\nabla_{\hat y}\,\ell_T=-\tfrac1H\,w(\delta)\,\Sigma^{-1}r \qquad\text{vs.}\qquad \nabla_{\hat y}\,\ell_{\mathrm{MSE}}=-\tfrac2H\,r .
$$

The loss parameters are trained jointly with the forecaster and discarded at test time, so **inference cost is unchanged**; optionally they define the predictive distribution $y\mid x\sim t_\nu(\hat y,\Sigma)$.

### 2.2 Covariance structures

| Variant | Covariance model | Parameters / channel (H = 96) | Cost | Note |
|---|---|---|---|---|
| **WST** | full Cholesky factor | 4,656 | O(H²) | not identifiable (Prop. 2) — ablation only |
| **WST-S** | circulant / spectral (rFFT eigenvalues) | 49 | O(H log H) | stationary approximation |
| **WST-AR(*p*)** ⭐ | stationary AR(*p*), partial autocorrelations κ = 0.999·tanh θ, Durbin–Levinson | *p*+1 (= 3 for *p* = 2) | O(*p*H), banded | **exact** inverse Cholesky factor (Prop. 1) |
| **WST-SAR** | (1−φ(B))(1−ΦB²⁴), step-down recursion | 4 | O((*p*+*s*)H) | seasonal extension (negative result) |

### 2.3 Training protocol: MSE warm start and cool-down (+WC)

When the learned lag-1 partial autocorrelation approaches one (15-minute data), AR whitening approaches differencing, $z_t\approx(r_t-r_{t-1})/\sqrt v$, and the *level* of the forecast is penalised only through the first step. **+WC** fixes this:

1. **Warm start** — 2 epochs of MSE (loss parameters frozen), so Σ and ν are learned from residuals of a sensible forecaster;
2. **Likelihood phase** — WST loss, early stopping on validation MSE;
3. **Cool-down** — 2 epochs of MSE from the selected model at its learning rate; a refitted model is kept only if its validation MSE improves.

Every phase is selected on validation MSE, so the procedure falls back to the MSE solution when the likelihood phase does not help. No extra hyper-parameter search.

### 2.4 Theory

| Result | Statement (informal) |
|---|---|
| **Theorem 1** — exact likelihood | $\ell_T = -\frac1H\log t_\nu(r;0,\Sigma)$ up to a constant; scale-mixture representation; the Gaussian loss is the limit ν → ∞ |
| **Theorem 2** — bounded, redescending gradient | $\|\nabla_z\rho_T\| = \frac{(\nu+H)\|z\|}{\nu+\|z\|^2}\le\frac{\nu+H}{2\sqrt\nu}$, → 0 for gross outliers (MSE: linear growth) |
| **Theorem 3** — influence of contamination | influence function bounded and vanishing for gross outliers |
| **Theorem 4** — scale estimate | Fisher-consistent fixed point $\Sigma=\mathbb E[w(\delta)rr^\top]$; monotone majorisation; the log-determinant is necessary |
| **Proposition 1** — exact AR whitening | the AR rows form the exact inverse Cholesky factor, including the first *p* steps |
| **Proposition 2** — statistical cost | KL excess ≈ d/(2n): 4,656 parameters (full) vs 3 (AR(2)) |

See [`docs/THEORY.md`](docs/THEORY.md) and Appendix A of the paper for the proofs.

---

## 3. 📊 Results

All numbers below are recomputed from the raw per-run JSON files by [`scripts/analyze_results.py`](scripts/analyze_results.py); full tables are in [`docs/RESULTS.md`](docs/RESULTS.md). Lower is better; negative % = ours better.

### 3.1 Against the official base-paper losses

Notebook C, ETTh1/ETTh2 × DLinear/MLP, 5 seeds, H = 96, 140 paired runs. † = line-by-line port of the authors' official loss, verified to 1e-6.

| WST-AR(2) vs. | MSE | FreDF† | Time-o1† | DistDF† |
|---|---|---|---|---|
| mean change of test MSE | **−5.06 %** | −0.02 % | **−2.94 %** | **−5.02 %** |
| pairs won | 20/20 | 13/20 | 20/20 | 20/20 |
| Wilcoxon *p* | <0.001 | 0.475 (n.s.) | <0.001 | <0.001 |

After every method tunes its own hyper-parameter, all WST variants beat the tuned FreDF†, Time-o1† and DistDF† with Holm-adjusted significance (paper, Table VI).

### 3.2 Eight-dataset benchmark (10 losses, RevIN)

ETTh1, ETTh2, ETTm1, ETTm2, Weather, Exchange, Electricity, Traffic × {DLinear, DLinear + RevIN} × 10 losses × 3 seeds = **480 runs**.

<p align="center"><img src="figures/fig_bench_rank.png" width="92%" alt="average ranks"></p>

| | without RevIN | with RevIN |
|---|---|---|
| Best average rank (24 dataset–seed blocks) | **AR(2)+WC 3.62** | **AR(2)+WC 3.02** |
| Friedman *p* | 1.2 × 10⁻⁵ | 3.0 × 10⁻⁸ |
| Ours best on … of 8 datasets | 6 | 6 |
| AR(2)+WC vs MSE | −2.20 %, Holm *p* = 0.021 | −0.61 %, 21/24, *p* < 0.001 |
| AR(2)+WC vs DBLoss / PS | −2.25 % / −4.24 % (significant) | −0.63 % / −2.15 % (significant) |
| AR(2)+WC vs FreDF† | −0.40 %, 18/24 (n.s.) | −0.28 %, 18/24 (n.s.) |

### 3.3 State-of-the-art backbones (Time-Series-Library)

Official [Time-Series-Library](https://github.com/thuml/Time-Series-Library) scripts, only `--loss` changed; H ∈ {96, 192, 336, 720}; **347 runs on NVIDIA T4 GPUs**.

| Backbone | Settings | Avg. rank MSE | FreDF | WST-AR(2) | **WST-AR(2)+WC** | +WC vs MSE | +WC vs FreDF |
|---|---|---|---|---|---|---|---|
| iTransformer | 24 | 2.27 | 2.75 | 3.42 | **1.56** | **−0.38 %** (17/24, *p* = 0.038) | **−2.69 %** (18/24, *p* = 0.004) |
| PatchTST | 12 | **1.54** | 2.67 | 3.33 | 2.46 | +2.41 % (0/12) | **−6.92 %** (8/12, *p* = 0.064) |
| TimeMixer | 24 | 3.25 | 2.17 | 2.50 | **2.08** | **−1.31 %** (17/24, *p* = 0.006) | +0.25 % (13/24, n.s.) |
| DLinear | 24 | 3.38 | 2.50 | 2.46 | **1.67** | **−9.58 %** (21/24, *p* < 0.001) | **−2.74 %** (18/24, *p* = 0.010) |
| **All** | **84** | 2.76 | 2.50 | 2.87 | **1.87** | **−2.87 %** (55/84, *p* < 0.001) | **−2.47 %** (57/84, *p* < 0.001) |

<p align="center"><img src="figures/fig_tslib_heat.png" width="42%" alt="TSLib heat map"></p>

Without the protocol, plain WST-AR(2) fails on 15-minute data (iTransformer ETTm1 +26 %, PatchTST ETTm1 +60 %); **+WC removes the failure**. With PatchTST (official settings tuned for MSE) the MSE loss stays best.

### 3.4 Robustness to label noise

| Training labels | MSE | FreDF† | WST-AR(2) |
|---|---|---|---|
| clean (ETTh1, DLinear) | 0.3901 | 0.3798 | 0.3791 |
| 10 % Gaussian noise (Kaggle re-run) | 0.3912 | 0.3801 | **0.3790** |
| 10 % Cauchy noise (Kaggle re-run) | 0.6777 | 0.4076 | **0.3790** |
| 30 % Cauchy noise, ETTh1 + ETTh2 (paper, Table VII) | — | — | **−59.8 % vs MSE, −11.3 % vs FreDF†** |

<p align="center"><img src="figures/fig16_robustness.png" width="70%" alt="robustness"></p>

### 3.5 Ablation: what matters?

500-run ablation (Notebook D), paired effects:

| Component | Effect on test MSE |
|---|---|
| Student-*t* instead of Gaussian (same covariance) | **−1.3 % to −4.5 %**, *p* ≤ 0.01 — the main driver |
| Structured covariance (AR(2)/spectral) vs isotropic | **−1.3 % / −1.6 %**, *p* < 0.001 |
| Log-determinant (spectral model) | −1.35 %, 11/12, *p* < 0.001 |
| Learned ν vs best fixed ν | equal (no tuning needed) |
| AR order 1, 4, 8, 16 vs 2 | no gain — *p* = 2 suffices |
| Seasonal factor (WST-SAR) vs AR(2) | +0.36 % (negative result) |
| Gaussian isotropic vs MSE (sanity check) | +0.10 %, *p* = 0.96 — equal, as Theorem 1 predicts |

<p align="center"><img src="figures/fig12_ablation_lik_cov_ar.png" width="85%" alt="ablation"></p>

### 3.6 Training cost

Per optimisation step relative to MSE (DLinear, banded implementation): **WST-AR(2) 1.61×**, WST-S 1.27×, full WST 1.68×, FreDF† 1.16×, WST-SAR 8.73×. With iTransformer on a GPU the 24 WST-AR(2)+WC runs took 1.12× the time of MSE and less than FreDF. Inference cost is identical for all losses.

---

## 4. 🗂 Repository structure

```
WST-Forecasting/
├── README.md                     ← you are here
├── paper/
│   ├── WST_Forecasting_Paper.pdf    IEEE paper (31 pages, proofs in Appendix A)
│   ├── WST_Forecasting_Paper.docx   same paper, IEEE two-column Word layout
│   ├── latex/                       Overleaf project (main.tex, refs.bib, tables/, figs/)
│   └── build/                       scripts that generated every table, figure, the PDF and the Word file
├── src/
│   ├── ettlib.py                 JAX library: data, backbones (DLinear, MLP, PatchTST-style, RevIN), all losses, training loop
│   ├── e_lib.py                  probabilistic scores, mechanism statistics, synthetic data with known truth
│   └── wst_loss_torch.py         PyTorch WSTLoss (AR / SAR) + FreDFLoss — drop-in criterion
├── tslib/
│   ├── patch_tslib.py            4 small patches that add --loss {MSE,FREDF,WST_AR,WST_SAR,WST_AR_WC} to Time-Series-Library
│   ├── wst_loss_torch.py         copy used by the patch
│   └── README.md
├── notebooks/                    self-contained, every result computed live (Kaggle / Colab)
│   ├── 00_WST_Complete_Notebook.ipynb   everything in one notebook (Parts 0–10)
│   ├── A_Baseline_WST_Loss.ipynb        first version of the loss
│   ├── B_Updated_Spectral_WST_Loss.ipynb  spectral + AR variants
│   ├── C_Official_Baselines_vs_Ours.ipynb main comparison + 8-dataset benchmark
│   ├── D_Ablation_Study_WST.ipynb       ablation blocks A–G
│   ├── E_Extended_Validation.ipynb      contamination, probabilistic, H = 720, synthetic, cost
│   └── F_SOTA_Backbones_TSLib.ipynb     iTransformer / PatchTST / TimeMixer / DLinear in TSLib (GPU)
├── scripts/
│   ├── analyze_results.py        recomputes every summary table/figure from results/
│   └── experiments/              stand-alone experiment scripts of Notebook E (run_e.py, …)
├── results/                      raw per-run JSON files (one file per training run) + CSV summaries
│   ├── notebook_C/  (main 140, robustness 30, tuning 144, benchmark 480)
│   ├── notebook_D/  (ablation 500)
│   ├── notebook_F/  (TSLib 347 + F_TSLib_all_results.csv)
│   ├── complete_notebook/  (Kaggle run of the complete notebook, incl. results_e_*.csv)
│   ├── kaggle_output_figures/  (figures produced inside the Kaggle runs)
│   └── summary/     (CSV tables written by scripts/analyze_results.py)
├── original_study/               code + ≈1,400 raw runs of the original study, proof-verification scripts
├── figures/                      figures used in the README and the paper
├── docs/
│   ├── RESULTS.md                every table, generated
│   ├── EXPERIMENTS.md            experiment catalogue ↔ research gaps
│   ├── REPRODUCE.md              step-by-step reproduction (Kaggle, Colab, local)
│   ├── THEORY.md                 equations, theorems and proof sketches
│   └── reports/                  Phase 1–3 project reports
├── requirements.txt · requirements-tslib.txt · CITATION.cff · LICENSE · .gitignore
```

---

## 5. 🚀 Quick start

```bash
git clone https://github.com/<your-github-username>/WST-Forecasting.git
cd WST-Forecasting
pip install -r requirements.txt
```

### Use the loss in any PyTorch forecaster

```python
import torch
from src.wst_loss_torch import WSTLoss

crit = WSTLoss(n_channels=7, p=2)                  # WST-AR(2); season=24 -> WST-SAR
opt = torch.optim.Adam(model.parameters(), lr=1e-4)
opt.add_param_group({"params": crit.parameters(), "lr": 3e-3})

for epoch in range(epochs):
    for x, y in train_loader:                       # pred, y: [batch, horizon, channels]
        pred = model(x)
        loss = torch.mean((pred - y) ** 2) if epoch < 2 else crit(pred, y)   # +W: 2 MSE warm-start epochs
        opt.zero_grad(); loss.backward(); opt.step()
    # early stopping on validation **MSE**; afterwards 2 MSE cool-down epochs from the best model (+C)
```

### Use the JAX library (paper experiments)

```python
import sys; sys.path.append("src")
import ettlib as E                                   # expects data/ETTh1.csv (see docs/REPRODUCE.md)

data = E.load_ett("ETTh1")
res = E.run(data, "dlinear", "ar_t2", seed=0, mse_warm=2, mse_cool=2)   # WST-AR(2)+WC
print(res["test_mse"], res["test_mae"])
```

Available losses include `mse`, `fredf_off`, `timeo1_off`, `distdf_off`, `ps`, `dbloss`, `wst`, `wst_spec`, `ar_t2`, `ar_t`, `wst_sar` and all ablation variants; backbones `dlinear`, `dlinear_revin`, `mlp`, `mlp_revin`, `patchtst`.

---

## 6. 🔁 Reproducing the paper

| Notebook | What it computes | Runs (FULL) | Hardware | Paper |
|---|---|---|---|---|
| `00_WST_Complete_Notebook` | everything below in one notebook | — | CPU/GPU | all |
| `C_Official_Baselines_vs_Ours` | main comparison, paired stats, robustness, tuning, 8-dataset benchmark | 794 | CPU (GPU faster) | §V-A–C, V-I, Tables V–VI, X–XI |
| `D_Ablation_Study_WST` | ablation blocks A–G | 500 | CPU | §VII, Tables XVIII–XX, XXIII |
| `E_Extended_Validation` | contamination, probabilistic scores, H = 720, synthetic truth, cost | ≈600 | CPU | §V-F–H, V-K, V-M |
| `F_SOTA_Backbones_TSLib` | iTransformer, PatchTST, TimeMixer, DLinear in TSLib | 347 | **GPU** (≈20 GPU-h) | §V-J, Tables XII–XIII |

Every notebook downloads its data itself (ETT from GitHub, the others from the Hugging Face mirror `thuml/Time-Series-Library`), writes one JSON per run and **skips runs that already exist**, so long jobs can be split over several Kaggle sessions. Set `FULL = True` for the paper grid. Step-by-step instructions, Kaggle tips and expected run times: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

Re-create all summary tables and figures from the stored runs:

```bash
python scripts/analyze_results.py
```

---

## 7. 🧪 Experiment catalogue

| # | Experiment | Research gap | Where |
|---|---|---|---|
| E1 | Paired comparison vs official FreDF / Time-o1 / DistDF ports (Wilcoxon, Holm, bootstrap CI) | G1, G5 | Notebook C |
| E2 | Fair hyper-parameter tuning of every method | G3, G5 | Notebook C / E |
| E3 | Label contamination (Gaussian / Cauchy, 10 / 30 %) | G1 | Notebook C / E |
| E4 | Probabilistic forecasts (NLL, CRPS, coverage, calibration) | G5 | Notebook E |
| E5 | Horizons 192 / 336 / 720, extra datasets, PatchTST-style backbone | G5 | Notebook E |
| E6 | Synthetic data with known AR(2)-*t* errors | G2 | Notebook E |
| E7 | Ablation A–G (likelihood × covariance, ν, log-det, AR order, noise, budget, seasonal) | G1–G3 | Notebook D |
| E8 | 8-dataset benchmark with RevIN, PS loss, DBLoss, Friedman + critical difference | G5 | Notebook C |
| E9 | Warm-start / cool-down protocol | G3 | Notebooks C, F |
| E10 | State-of-the-art backbones in the official TSLib | G5 | Notebook F |
| E11 | Training cost (banded implementation) | G5 | complete notebook |

Details and run counts: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## 8. 📚 Related work

### Training objectives for multi-step forecasting (base papers ⭐)

| Paper | Venue | Idea | Compared here |
|---|---|---|---|
| ⭐ FreDF: Learning to Forecast in the Frequency Domain | ICLR 2025 | ℓ₁ alignment of rFFT coefficients + MSE | official port† + TSLib |
| ⭐ Time-o1: Time-Series Forecasting Needs Transformed Label Alignment | NeurIPS 2025 | align PCA components of the labels | official port† |
| ⭐ DistDF: Time-Series Forecasting Needs Joint-Distribution Wasserstein Alignment | ICLR 2026 | joint Bures–Wasserstein bound | official port† |
| Quadratic Direct Forecast (QDF) | ICLR 2026 | learned quadratic weighting matrix | special case (Sec. III) |
| Patch-wise Structural Loss (PS loss) | ICML 2025 | patch correlation / variance / mean terms | simplified§ |
| DBLoss: Decomposition-based Loss | NeurIPS 2025 | trend / seasonal decomposition loss | simplified§ |
| RI-Loss: Learnable Residual-Informed Loss | AAAI 2026 | learned residual weighting | discussed |
| Information Geometry Loss | ICML 2026 | geometry-aware objective | discussed |

### Correlated errors and likelihoods

| Paper | Venue |
|---|---|
| Adjusting for Autocorrelated Errors in Neural Networks for Time Series | NeurIPS 2021 |
| Multivariate Probabilistic Time Series Forecasting with Correlated Errors | NeurIPS 2024 |
| Better Batch for Deep Probabilistic Time Series Forecasting | AISTATS 2024 |
| Whittle Networks: A Deep Likelihood Model for Time Series | ICML 2021 |
| Enforcing Stationarity through the Prior in Vector Autoregressions | J. Comput. Graph. Statist. 2023 |

### Backbones and benchmarks

| Model / resource | Venue | Used as |
|---|---|---|
| DLinear — Are Transformers Effective for Time Series Forecasting? | AAAI 2023 | backbone (JAX + TSLib) |
| PatchTST — A Time Series is Worth 64 Words | ICLR 2023 | backbone (JAX-style + TSLib) |
| iTransformer | ICLR 2024 | backbone (TSLib) |
| TimeMixer | ICLR 2024 | backbone (TSLib) |
| RevIN — Reversible Instance Normalization | ICLR 2022 | DLinear + RevIN |
| TimesNet / [Time-Series-Library](https://github.com/thuml/Time-Series-Library) | ICLR 2023 | official training scripts |
| Informer (ETT datasets, [ETDataset](https://github.com/zhouhaoyi/ETDataset)) | AAAI 2021 | data |
| Autoformer (Weather) · [LSTNet data](https://github.com/laiguokun/multivariate-time-series-data) (Exchange, Electricity, Traffic) | NeurIPS 2021 | data |

The full bibliography (28 entries) is in [`paper/latex/refs.bib`](paper/latex/refs.bib).

---

## 9. ⚠️ Limitations (honest notes)

- **Dataset dependence.** Gains are large on ETTh2, ETTm2 and at long horizons, small on Electricity, Traffic and Weather. **ETTm1** remains the hardest dataset: FreDF† is best there in the benchmark.
- **Use the protocol.** On 15-minute data the plain likelihood can hurt strongly (iTransformer ETTm1 +26 %); always train with **+WC**.
- **PatchTST.** With its MSE-tuned official settings no alternative loss beats the MSE (+WC: +2.4 %, but −6.9 % vs FreDF); PatchTST was completed on 3 of 6 datasets within the GPU budget.
- **Margin over FreDF** is small: significant in the TSLib study (−2.47 %, *p* < 0.001) and after tuning, not after Holm correction in the benchmark.
- **One seed in TSLib** (library default 2021); settings, not seeds, are the unit of those tests.
- **Full covariance is not identifiable**; WST-SAR brings no gain and is 8.7× slower per step; DistDF with the authors' weight is practically identical to MSE on small backbones.

---

## 10. 🤝 Team, acknowledgements and license

- **Team:** Aafreen Zahra Kazmi, [Co-author 2], [Co-author 3] — Department of Artificial Intelligence, FAST-NUCES Islamabad.
- **Course:** Mathematical Foundations for AI (MAI-1B), Fall 2026. [Instructor acknowledgement to be added.]
- **Data:** ETDataset, the LSTNet multivariate time-series collection and the Time-Series-Library dataset mirror; **code** of the base papers was used only to verify our loss ports.
- **AI assistance:** an AI assistant (Claude, Anthropic) was used for implementing code, running experiments and drafting text; the authors designed the study and verified the code, results and text.
- **License:** [MIT](LICENSE) for the code in this repository. Datasets and third-party libraries keep their own licenses.

<div align="center">

⭐ If this repository helps your research, please star it and cite the paper. Issues and pull requests are welcome!

</div>
