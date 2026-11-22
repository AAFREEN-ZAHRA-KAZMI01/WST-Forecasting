const fs = require('fs');
const D = JSON.parse(fs.readFileSync('ar_data.json', 'utf8'));
const X = JSON.parse(fs.readFileSync('ext_data.json', 'utf8'));
const FX = JSON.parse(fs.readFileSync('fix_data.json', 'utf8'));
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType,
  HeadingLevel, Footer, PageNumber, BorderStyle, VerticalAlign, ImageRun, LevelFormat, ExternalHyperlink,
} = require('docx');
const FONT = 'Times New Roman';
const A4W = 11906, A4H = 16838, MARG = 1200, CW = A4W - 2 * MARG;     // content width in DXA

function runs(text, base = {}) {
  const out = []; const re = /(\*\*[^*]+\*\*|\[\[[^\]]+\]\])/g; let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ ...base, text: text.slice(last, m.index), font: FONT }));
    const t = m[0];
    if (t.startsWith('**')) out.push(new TextRun({ ...base, text: t.slice(2, -2), bold: true, font: FONT }));
    else if (t.startsWith('[[')) out.push(new TextRun({ ...base, text: t.slice(2, -2), highlight: 'yellow', font: FONT }));
    else out.push(new TextRun({ ...base, text: t.slice(1, -1), italics: true, font: FONT }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ ...base, text: text.slice(last), font: FONT }));
  return out;
}
const P = (t, o = {}) => new Paragraph({ alignment: o.align || AlignmentType.JUSTIFIED, keepNext: o.keepNext,
  spacing: { after: o.after ?? 110, line: 262 }, indent: o.indent, children: runs(t, { size: o.size || 22 }) });
const H1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, keepNext: true, spacing: { before: 260, after: 120 },
  children: [new TextRun({ text: t, bold: true, size: 26, font: FONT })] });
const H2 = t => new Paragraph({ heading: HeadingLevel.HEADING_2, keepNext: true, spacing: { before: 180, after: 80 },
  children: [new TextRun({ text: t, bold: true, size: 23, font: FONT })] });
const EQ = t => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 120 },
  children: [new TextRun({ text: t, italics: true, size: 22, font: 'Cambria Math' })] });
const BUL = t => new Paragraph({ numbering: { reference: 'bul', level: 0 }, alignment: AlignmentType.JUSTIFIED,
  spacing: { after: 90, line: 262 }, children: runs(t, { size: 22 }) });
const CAP = t => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 40, after: 160 },
  children: runs(t, { size: 18, color: '52514E' }) });

const border = { style: BorderStyle.SINGLE, size: 4, color: '808080' };
const borders = { top: border, bottom: border, left: border, right: border };
function cell(text, w, o = {}) {
  return new TableCell({ width: { size: w, type: WidthType.DXA }, borders, verticalAlign: VerticalAlign.CENTER,
    shading: o.fill ? { fill: o.fill, type: ShadingType.CLEAR, color: 'auto' } : undefined,
    margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: [new Paragraph({ alignment: o.align || AlignmentType.CENTER, spacing: { after: 20, line: 240 },
      children: runs(text, { size: o.size || 18, bold: o.bold }) })] });
}
function table(cols, header, rows, o = {}) {
  const total = cols.reduce((a, b) => a + b, 0);
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: cols, rows: [
    new TableRow({ tableHeader: true, cantSplit: true, children: header.map((h, i) => cell(h, cols[i], { bold: true, fill: 'D9E2F3', size: o.size, align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER })) }),
    ...rows.map(r => new TableRow({ cantSplit: true, children: r.map((c, i) => {
      const bold = c && typeof c === 'object' ? c.bold : false; const txt = c && typeof c === 'object' ? c.t : c;
      return cell(txt, cols[i], { size: o.size, bold, align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, fill: c && c.fill });
    }) })) ] });
}
function resTable(rows) {
  const cols = [2500, ...Array(4).fill((CW - 2500) / 4)].map(Math.floor);
  cols[0] += CW - cols.reduce((a, b) => a + b, 0);
  const body = rows.map(r => [r.loss, ...r.cells.map((c, j) => ({ t: c, bold: r.bold ? r.bold[j] : false }))]);
  return table(cols, ['Loss', ...D.cols], body, { size: 18 });
}
function fig(name, widthPx) {
  const [w, h] = D.figs[name];
  return new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 100, after: 20 },
    children: [new ImageRun({ type: 'png', data: fs.readFileSync(`figs/${name}.png`),
      transformation: { width: widthPx, height: Math.round(widthPx * h / w) },
      altText: { title: name, description: name, name } })] });
}
const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: 'Page ', size: 18, font: FONT }), new TextRun({ children: [PageNumber.CURRENT], size: 18, font: FONT })] })] });

const LINK = (text, url) => new ExternalHyperlink({ link: url, children: [new TextRun({ text, style: 'Hyperlink', color: '1F4E9A', underline: {}, size: 18, font: FONT })] });
const T = (t, sz) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: t, bold: true, size: sz, font: FONT })] });
const PF = t => new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 100, line: 262 }, indent: { left: 360 }, children: runs(t, { size: 22 }) });

const c = [];
c.push(T('PHASE II — ADDENDUM 2', 30), T('ARST: AR-whitened Student-t loss — structure, theory and validation', 25));
c.push(P('Mathematical Foundations for AI — FAST-NUCES (MAI-1B). This addendum adds a structurally new covariance model to our Student-t loss, proves its properties, and tests it against MSE, FreDF-style and our earlier WST variants with paired seeds. It states plainly where the new model helps and where it does not.', { align: AlignmentType.CENTER, after: 160 }));

c.push(H1('1. Summary'));
c.push(BUL('**What is new:** a Student-t forecasting loss whose horizon covariance is an exact, stationary AR(p) process parameterised by partial autocorrelations (Levinson–Durbin), so the whitening is a banded filter and the precision matrix is p-banded. It has p + 1 parameters per channel instead of 4,656 (full Σ) or 49 (spectral).'));
c.push(BUL('**What is proved:** (A) the whitening is the exact inverse Cholesky factor of the AR(p) covariance, (B) bounded and redescending influence of label outliers on the learned predictor, with a first-order bias formula, (C) an asymptotic d/(2n) excess-risk law that quantifies the cost of a large covariance model. Each statement was checked numerically.'));
c.push(BUL('**What the experiments show (5 seeds, 8 settings, 40 paired seed-comparisons):** all our Student-t variants beat MSE by about 5 % (40/40 pairs) and the FreDF-style loss by 1.1–1.7 % (38–39/40). The new AR model matches, but does not clearly beat, the earlier WST: ARST with p = 2 reaches the same accuracy with 3 instead of 4,656 parameters per channel; p = 8 is not better than WST (+0.06 %).'));
c.push(BUL('**Extended validation (Section 7):** at horizons 192 and 336 the gain over MSE grows on ETTh1 (−3 to −4 % for WST) and especially ETTh2 (−8 to −14 %); on ETTm1 at horizon 96 WST v1 and ARST are *worse* than MSE (+1.6 to +1.9 %), so the effect is not universal; Section 8 shows that choosing among our variants by validation MSE removes this weakness (ETTm1: −1.1 % vs MSE).'));
c.push(BUL('**What we cannot claim:** “best in every setting”. WST v1 is best on ETTh1 DLinear, the spectral variant is best on ETTh2 MLP, ARST p = 2 is best on ETTh2 DLinear. The honest claim is a parsimonious, provably robust loss with a consistent ≈5 % gain over MSE and ≈1–2 % over FreDF-style on these benchmarks.'));

c.push(H1('2. Method'));
c.push(P('For one channel, let r ∈ ℝᴴ (H = 96) be the forecast residual. Model it as a zero-mean stationary AR(p) process with marginal variance v₀ and partial autocorrelations κ_j = 0.999·tanh(θ_j), j = 1,…,p. The Levinson–Durbin recursions give the order-m predictors and prediction variances:'));
c.push(EQ('φ^(m)_m = κ_m ,   φ^(m)_j = φ^(m−1)_j − κ_m φ^(m−1)_(m−j) (j < m) ,   v_m = v_(m−1)(1 − κ_m²)'));
c.push(P('With m_t = min(t−1, p), the normalised innovations are z_t = (r_t − Σ_{j≤m_t} φ^(m_t)_j r_{t−j}) / √v_{m_t}, and ½ log|Σ| = ½ Σ_t log v_{m_t}. The loss is the Student-t negative log-likelihood of Proposition 1 in the earlier proofs document, with these z and log-determinant:'));
c.push(EQ('ℓ_ARST = (1/H)[ ((ν+H)/2) log(1 + ‖z‖²/ν) + ½ Σ_t log v_{m_t} + log Γ(ν/2) − log Γ((ν+H)/2) + (H/2) log ν ]'));
c.push(P('ν is learned (ν = 2.05 + softplus(η)); κ and v₀ are learned per channel by gradient descent with the same optimiser settings as before (loss parameters lr 3·10⁻³, initial κ = 0, v₀ = 1, i.e. Σ = I). The order p = 8 was fixed before the experiments; p = 2, 4, 16 are ablations. “ARST-G” is the Gaussian version (ν → ∞ in the likelihood).'));

c.push(H1('3. Position relative to existing work'));
c.push(P('The nearest work we found is Sun et al., “Adjusting for Autocorrelated Errors in Neural Networks for Time Series” (NeurIPS 2021, arXiv 2101.12578): they learn an AR(1) coefficient ρ (with tanh for stationarity) jointly with the network, for one-step-ahead forecasting, under Gaussian errors and MSE, by quasi-differencing inputs and targets. Quadratic Direct Forecast (arXiv 2511.00053) learns a full Gaussian covariance over the forecast horizon. Prais–Winsten / Cochrane–Orcutt are the classical econometric versions of AR-error GLS.'));
c.push(P('What differs in ours: (i) AR(p) with a partial-autocorrelation parameterisation covering every stationary AR(p) without constraints, (ii) the exact likelihood including the first p steps, (iii) applied to the multi-step horizon residual vector, (iv) Student-t instead of Gaussian, with learned ν, and (v) the theorems below. **AR-error modelling itself is classical and must be cited as such.** Our search was limited; novelty of the combination is not verified.'));
c.push(P('Sources: ', { after: 40, keepNext: true }));
for (const [t, u] of [
  ['Adjusting for Autocorrelated Errors in Neural Networks for Time Series (NeurIPS 2021)', 'https://arxiv.org/pdf/2101.12578'],
  ['Quadratic Direct Forecast for Training Multi-Step Time-Series Forecast Models (arXiv 2511.00053)', 'https://arxiv.org/html/2511.00053'],
  ['Partial autocorrelation parameterisation of models with unit roots (arXiv 2208.05055), related use of the PACF parameterisation', 'https://arxiv.org/pdf/2208.05055'],
]) c.push(new Paragraph({ numbering: { reference: 'bul', level: 0 }, spacing: { after: 50 }, children: [LINK(t, u)] }));
c.push(P('The PACF parameterisation of stationary AR models (Barndorff-Nielsen & Schou 1973; Monahan 1984) and the Durbin–Levinson recursion (Durbin 1960; Brockwell & Davis) are classical and are cited from general knowledge; their original papers were not opened in this search. The influence-function framework is Hampel et al. (1986).', { size: 18, after: 100 }));

c.push(H1('4. Theory'));
c.push(H2('Theorem A (exact AR whitening)'));
c.push(P('**Claim.** Let κ ∈ (−1,1)ᵖ, v₀ > 0, and let r be the zero-mean Gaussian stationary AR(p) process with PACF κ and variance v₀, observed at t = 1,…,H. With φ^(m), v_m as above and m_t = min(t−1, p), the prediction errors ε_t = r_t − Σ_{j≤m_t} φ^(m_t)_j r_{t−j} are independent N(0, v_{m_t}). Hence Σ⁻¹ = AᵀD⁻¹A with A unit lower-triangular and p-banded, D = diag(v_{m_t}), log|Σ| = Σ_t log v_{m_t}, and L⁻¹ = D^{−1/2}A is the inverse Cholesky factor of Σ. Every stationary AR(p) arises from exactly one κ ∈ (−1,1)ᵖ.'));
c.push(PF('**Proof.** (1) Durbin–Levinson: for a stationary process with PACF κ, the best linear predictor of r_t from its m previous values has coefficients φ^(m) satisfying φ^(m)_m = κ_m, φ^(m)_j = φ^(m−1)_j − κ_m φ^(m−1)_{m−j}, and error variance v_m = v_{m−1}(1 − κ_m²). (2) For a Gaussian process the best linear predictor is the conditional mean, and the prediction error is independent of the conditioning variables. Conditioning on all t−1 earlier values uses order m = t−1 when t−1 < p. Since κ_j = 0 for j > p, the order-m predictor for m ≥ p equals the order-p predictor and v_m = v_p. (3) ε_t is independent of (r₁,…,r_{t−1}), and ε₁,…,ε_{t−1} are functions of those, so the ε_t are mutually independent; the chain rule gives the density ∏ N(ε_t; 0, v_{m_t}), i.e. the stated quadratic form and determinant (A is unit lower-triangular, so det A = 1). (4) The bijection between (−1,1)ᵖ and the stationary AR(p) coefficients is the classical PACF parameterisation. ∎'));
c.push(P('**Corollary.** The multivariate-t density is elliptical, so its NLL depends on Σ only through rᵀΣ⁻¹r and log|Σ|; ARST is therefore WST with Σ restricted to the AR(p) Toeplitz manifold, i.e. to p-banded precision matrices. **Numerical check (H = 96, p = 8):** compared with the Toeplitz covariance built independently from Yule–Walker, the relative error of Σ⁻¹ is 4·10⁻⁷–10⁻⁶ (float32 precision) and the log-determinants agree to 6 digits.', { indent: { left: 360 } }));

c.push(H2('Theorem B (label outliers: bounded, redescending influence)'));
c.push(P('**Setting.** Predictor f_β(x) ∈ ℝᴴ with Jacobian J_β(x) = ∂f/∂β, loss ℓ(r) = ρ_T(L⁻¹r), ψ(x,y;β) = −J_β(x)ᵀ L⁻ᵀ ∇_zρ_T(z), z = L⁻¹(y − f_β(x)). Let β₀ solve E_{P₀}ψ = 0 with M = −E_{P₀}[∂ψ/∂β] positive definite at β₀, and let P_ε = (1−ε)P₀ + ε δ_{(x₀,y₀)}.'));
c.push(P('**Claim.** (i) β(P_ε) = β₀ + ε·IF(x₀,y₀) + O(ε²) with IF = M⁻¹ψ(x₀,y₀;β₀). (ii) For the Student-t loss, ‖IF‖ ≤ ‖M⁻¹‖₂ ‖J(x₀)‖₂ ‖L⁻¹‖₂ (ν+H)/(2√ν) for every y₀. (iii) IF(x₀,y₀) → 0 as ‖y₀‖ → ∞ (redescending). (iv) For the Gaussian/MSE loss, ‖IF‖ grows linearly in ‖y₀‖.'));
c.push(PF('**Proof.** (i) Define G(β,ε) = (1−ε)E_{P₀}ψ(β) + εψ(x₀,y₀;β). Then G(β₀,0) = 0 and ∂G/∂β(β₀,0) = −M is invertible, so the implicit function theorem gives a C¹ solution β(ε) with dβ/dε(0) = M⁻¹ψ(x₀,y₀;β₀), which is the stated first-order expansion (Hampel et al. 1986). (ii) ‖ψ‖ ≤ ‖J‖₂‖L⁻ᵀ‖₂‖∇_zρ_T‖ and ‖∇_zρ_T‖ ≤ (ν+H)/(2√ν) by Proposition 3 of the proofs document. (iii) ‖∇_zρ_T‖ = (ν+H)s/(ν+s²) with s = ‖z‖; for fixed x₀, s → ∞ as ‖y₀‖ → ∞ and the expression tends to 0. (iv) For ρ = ½‖z‖², ∇_zρ = z, so ψ = −J(x₀)ᵀΣ⁻¹(y₀ − f(x₀)), which is affine in y₀ and unbounded whenever J(x₀)ᵀΣ⁻¹ has nonzero image. ∎'));
c.push(P('**Caveats.** M is the expectation of a Hessian that is indefinite for ‖z‖² > ν (the t-loss is not convex), so positive definiteness of M is an assumption at the true parameter; with a redescending loss several local minima can exist and the result is local. This is a first-order statement in ε. **Numerical check (linear 2→3 regression, ν = 5, ε = 0.01):** bias of the fitted coefficients for an outlier shifted by 2, 5, 10, 30, 100, 1000 label units: MSE 0.029, 0.072, 0.145, 0.433, 1.44, 14.4 (linear growth); Student-t 0.024, 0.014, 0.0074, 0.0025, 0.0008, 0.00008 (bounded, redescending to 0).', { indent: { left: 360 } }));

c.push(H2('Theorem C (parameter cost: d/(2n) law)'));
c.push(P('**Claim (first-order, well-specified case).** If the covariance model is a regular d-parameter family containing the truth and θ̂ is the maximum-likelihood estimator from n independent samples, then E[KL(p_θ₀ ‖ p_θ̂)] = d/(2n) + o(1/n).'));
c.push(PF('**Proof sketch.** A second-order Taylor expansion gives KL(p_θ₀‖p_θ̂) = ½(θ̂−θ₀)ᵀ I(θ₀)(θ̂−θ₀) + o(‖θ̂−θ₀‖²). By asymptotic normality, n(θ̂−θ₀)ᵀI(θ₀)(θ̂−θ₀) → χ²_d, whose mean is d. ∎'));
c.push(P('**Reading.** With n ≈ 8,545 training windows, the excess KL per window and channel is ≈ 0.272 nats for a full Σ (d = 4,656), 0.0029 for the spectral model (d = 49), 0.0005 for AR(8) (d = 9) and 0.0002 for AR(2). **Limits:** windows overlap, so the effective n is smaller; the AR/spectral families can be misspecified, which adds a bias term that this law does not cover; and it concerns covariance estimation, not the end-to-end forecast error. **Numerical check:** for a full-covariance Gaussian MLE the simulated excess KL is 0.0070, 0.0052, 0.0058 versus d/(2n) = 0.0069, 0.0053, 0.0058 (H = 10, 20, 30). Our experiments are consistent with the qualitative message (a larger p is not better: ETTh2 MLP 0.2844 for p = 2 versus 0.2880 for p = 16) but do not prove it.', { indent: { left: 360 } }));

c.push(H1('5. Experiments'));
c.push(P('Protocol as in the main report: ETTh1/ETTh2, input 96 → horizon 96, DLinear and MLP, clean and 10 %-label-contaminated training, Adam with early stopping (patience 3) on validation MSE. Tables 1 and 3 use 3 seeds for every method (seeds 0–2); Table 2 uses 5 seeds for the key methods (MSE and FreDF-style from the main study, same seeds). MSE and FreDF-style are our simplified re-implementations, not official code. Bold = best in row.'));
const cw7 = [2200, ...Array(7).fill(0)].map((x, i) => i ? Math.floor((CW - 2200) / 7) : x); cw7[0] += CW - cw7.reduce((a, b) => a + b, 0);
c.push(P('**Table 1.** Mean test MSE, 3 seeds.', { keepNext: true, after: 60 }));
c.push(table(cw7, ['Setting', 'MSE', 'FreDF', 'WST v1', 'Spectral v2', 'ARST p=2', 'ARST p=8', 'AR-Gauss'], D.rows3, { size: 15 }));
c.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
const cw6 = [2400, ...Array(6).fill(0)].map((x, i) => i ? Math.floor((CW - 2400) / 6) : x); cw6[0] += CW - cw6.reduce((a, b) => a + b, 0);
c.push(P('**Table 2.** Mean test MSE, 5 seeds, key methods.', { keepNext: true, after: 60 }));
c.push(table(cw6, ['Setting', 'MSE', 'FreDF', 'WST v1', 'Spectral v2', 'ARST p=2', 'ARST p=8'], D.rows5, { size: 16 }));
c.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
c.push(P('**Table 3.** Paired comparison over 5 seeds × 8 settings = 40 seed-pairs. “Mean %” is the average per-seed change of the method relative to the reference (negative = better); “cells” counts settings (out of 8) where the mean is better; “seeds” counts seed-pairs (out of 40); p is the Wilcoxon signed-rank p-value, not corrected for the 14 comparisons shown.', { keepNext: true, after: 60 }));
const cw3 = [2300, 2300, 1000, 900, 900, 1000, CW - 8400]; 
c.push(table(cw3, ['Method', 'Reference', 'Mean %', 'Cells', 'Seeds', 'Wilcoxon p', 'Best / worst cell %'],
  D.paired5.map(r => [r[0], r[1], r[2], `${r[3]}/${r[4]}`, `${r[5]}/${r[6]}`, r[7] === '0' ? '<0.001' : r[7], `${r[8]} / ${r[9]}`]), { size: 15 }));
c.push(new Paragraph({ spacing: { after: 100 }, children: [] }));
const fw = 560, [fw0, fh0] = D.fig;
c.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 100, after: 20 }, children: [new ImageRun({ type: 'png', data: fs.readFileSync('figs/fig9_ar_vs_baselines.png'), transformation: { width: fw, height: Math.round(fw * fh0 / fw0) }, altText: { title: 'fig9', description: 'ARST versus baselines', name: 'fig9' } })] }));
c.push(CAP('Figure 1. Test-MSE change of the structured-covariance variants relative to MSE (left) and to WST v1 (right); each dot is one of the 8 settings (3-seed means), the large marker is the mean.'));

c.push(H1('6. Interpretation'));
c.push(BUL('**Robust, consistent gain over the baselines.** Every Student-t variant improves on MSE in all 8 settings and in all 40 seed-pairs (−5.1 % to −5.6 % on average), and on FreDF-style in 38–39 of 40 pairs (−1.1 % to −1.7 %).'));
c.push(BUL('**The new structure gives parsimony, not extra accuracy.** ARST p = 2 vs WST v1: −0.31 % on average (p = 0.017 uncorrected, 4 of 8 settings better); after correcting for 14 comparisons this is not significant. ARST p = 8 vs WST v1: +0.06 % (p = 0.13). So a 3-parameter AR(2) covariance reaches the accuracy of a 4,656-parameter covariance.'));
c.push(BUL('**Spectral Σ still has the largest single gain** (ETTh2 MLP: −2.5 % vs WST v1), while ETTh1 DLinear prefers WST v1 (ARST and spectral are 0.2–1 % worse there).'));
c.push(BUL('**The Student-t part is what makes it work.** The Gaussian AR variant is on average 3.6 % worse than WST v1 and up to 14 % worse on ETTh2 DLinear, the same instability as the Gaussian full-Σ model.'));
c.push(BUL('**Larger p is not better.** On ETTh2 the error increases from p = 2 to p = 16, in line with Theorem C, but we did not test this cause directly.'));
c.push(H2('Limitations'));
c.push(P('The main study uses two datasets, two backbones and horizon 96 (five seeds for the key methods, three for the ablations); Section 7 adds horizons 192 and 336 and ETTm1 with three seeds, clean training only, and ETTm1 with one backbone. Baselines are our own simplified re-implementations with untuned hyper-parameters. p = 8 was fixed a priori; p = 2 became the preferred order only after seeing the ablation, so its advantage over WST is an exploratory finding. The contamination protocol is mild. Novelty of the combination relative to the literature is not formally verified.'));
c.push(H2('Suggested claim for the paper'));
c.push(P('“We propose a Student-t forecasting loss with an exact stationary-AR(p) covariance over the horizon, parameterised by partial autocorrelations. We prove that it is the exact AR(p) likelihood (Theorem A), that label outliers have bounded and redescending influence (Theorem B), and quantify the parameter cost of the covariance model (Theorem C). On ETTh1/ETTh2 it improves on MSE by about 5 % and on a FreDF-style loss by about 1–2 %, and an AR(2) covariance with three parameters per channel matches a full learned covariance with 4,656.” Add that the gain is largest at long horizons on ETTh2 and absent on ETTm1 at horizon 96. Avoid stating that the loss is the best method overall or that learning a covariance over the horizon is new.'));

c.push(H1('7. Extended validation: longer horizons and ETTm1'));
c.push(P('To test whether the effect is limited to horizon 96 on two datasets, we added horizons 192 and 336 on ETTh1 and ETTh2 (DLinear and MLP) and ETTm1 at horizon 96 (DLinear only, the 15-minute dataset with four times more windows). Clean training, 3 seeds (0–2), same optimiser and early stopping; MSE, FreDF-style, WST v1, Spectral-WST and ARST p = 2 were rerun in each setting (135 runs). Weather could not be added because the dataset was not reachable from the workspace.'));
const cwx = [2500, ...Array(5).fill(0)].map((x, i) => i ? Math.floor((CW - 2500) / 5) : x); cwx[0] += CW - cwx.reduce((a, b) => a + b, 0);
c.push(P('**Table 4.** Mean test MSE over 3 seeds. Bold = best in row.', { keepNext: true, after: 60 }));
c.push(table(cwx, ['Setting', 'MSE', 'FreDF', 'WST v1', 'Spectral', 'ARST p=2'], X.rows, { size: 16 }));
c.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
c.push(P('**Table 5.** Paired comparison over all 9 settings × 3 seeds = 27 seed-pairs (negative = method better; Wilcoxon p uncorrected).', { keepNext: true, after: 60 }));
const cwp = [1800, 1500, 1000, 900, 900, 1100, CW - 7200];
c.push(table(cwp, ['Method', 'Reference', 'Mean %', 'Cells', 'Seeds', 'Wilcoxon p', 'Best / worst cell %'], X.paired, { size: 15 }));
c.push(new Paragraph({ spacing: { after: 100 }, children: [] }));
const [xw, xh] = X.fig;
c.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 100, after: 20 }, children: [new ImageRun({ type: 'png', data: fs.readFileSync('figs/fig10_extended_validation.png'), transformation: { width: 540, height: Math.round(540 * xh / xw) }, altText: { title: 'fig10', description: 'extended validation', name: 'fig10' } })] }));
c.push(CAP('Figure 2. Mean test-MSE change relative to MSE by dataset and horizon (3 seeds, DLinear and MLP averaged; ETTm1 DLinear only).'));
c.push(H2('What the extended study shows'));
c.push(BUL('**The gain grows with the horizon on ETTh1/ETTh2.** The average improvement over MSE of WST v1 rises from −3.3 % (ETTh1, H192) to −4.0 % (H336) and from −7.6 % (ETTh2, H192) to −11.3 % (H336); the spectral variant reaches −10.7 % and −14.0 % on ETTh2. The MSE baseline also becomes less stable at long horizons (ETTh2 DLinear H336: 0.545 ± 0.024 against 0.420–0.431 ± 0.001 for the Student-t losses), so part of this gain is a variance and overfitting effect of the baseline.'));
c.push(BUL('**Over all 27 pairs** ARST p = 2 improves on MSE by 6.0 % (24/27) and on FreDF-style by 2.9 % (23/27); Spectral-WST by 6.9 % (27/27) and 3.8 % (24/27); WST v1 by 5.6 % (24/27) and 2.5 % (19/27). Spectral-WST is also better than WST v1 (−1.3 %, p = 0.016 uncorrected, 15/27 pairs), mainly on ETTh2; ARST p = 2 is not distinguishable from WST v1 (−0.4 %, p = 0.24).'));
c.push(BUL('**ETTm1 at horizon 96 is a counter-example.** WST v1 (+1.9 %) and ARST p = 2 (+1.6 %) are worse than MSE, and FreDF-style (0.3391) and Spectral-WST (0.3393) are the best. We did not investigate why (candidate explanations such as stronger residual structure in 15-minute data are untested), and we only ran one backbone and three seeds there. The claim must therefore be restricted to the settings tested.'));
c.push(BUL('**Ranking is not universal.** WST v1 is best on all four ETTh1 settings, Spectral-WST on all four ETTh2 settings, and FreDF-style marginally on ETTm1.'));

c.push(H1('8. Fixing the ETTm1 weakness'));
c.push(P('Section 7 showed that WST v1 and ARST p = 2 are worse than MSE on ETTm1 at horizon 96 (+1.9 % and +1.6 %). We tried to understand and fix this on ETTm1 DLinear with 3 seeds (all numbers are test MSE after early stopping; MSE = 0.3432).'));
c.push(H2('8.1 Diagnosis'));
c.push(BUL('On ETTm1 the MSE-trained DLinear already overfits after the first epoch (best epoch 1; validation MSE 0.3949, 0.3975, 0.4037, 0.4104). Every method stops at epoch 1 there, and WST/ARST are still calibrating Σ and ν in that first epoch (validation 0.4069 versus 0.3949 for MSE).'));
c.push(BUL('The residual structure is not unusual: excess kurtosis 8.9 (ETTh1: 7.2), PACF 0.93, 0.27, 0.08 at lags 1–3 (ETTh1: 0.85, −0.03, −0.10). So heavy tails and autocorrelation are present on both datasets and do not by themselves explain the failure.'));
c.push(H2('8.2 Fixes tried'));
const cwf = [2900, 2500, 2100, CW - 7500];
c.push(P('**Table 6.** ETTm1, H = 96, DLinear, 3 seeds. “vs MSE” is the percentage change relative to MSE (0.3432); negative = better.', { keepNext: true, after: 60 }));
c.push(table(cwf, ['Change', 'Loss', 'Test MSE', 'vs MSE %'], FX.fix, { size: 16 }));
c.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
c.push(BUL('**Lower learning rate (3·10⁻⁴), Σ/ν warm-up (network frozen for 500 steps), and a larger ν floor (ν ≥ 10) did not fix it.** The ν-floor result also argues against “too heavy tails” as the cause.'));
c.push(BUL('**An MSE anchor (adding 1.0·MSE to the loss) reduces the gap from about +1.9 % to +0.3 %** but still does not beat MSE or FreDF-style.'));
c.push(BUL('**Spectral-WST already works on ETTm1** (0.3393, −1.1 % vs MSE, equal to FreDF-style 0.3391). A plausible reason is that its per-frequency scales model the residual spectrum better than a full or AR(2) covariance, but we did not test this explanation.'));
c.push(H2('8.3 Choosing the variant by validation MSE'));
c.push(P('For each setting we picked, among WST v1, Spectral-WST and ARST p = 2, the variant with the lowest mean validation MSE (no test data used) and report its test MSE (3–5 seed means). This costs three trainings instead of one.'));
const cwv = [2300, 1300, 1200, 1300, 1000, 1000, CW - 8100];
c.push(P('**Table 7.** Validation-selected variant versus MSE, 13 settings (clean training, early stopping).', { keepNext: true, after: 60 }));
c.push(table(cwv, ['Setting', 'Chosen', 'Test MSE', 'Best in hindsight', 'MSE', 'Chosen vs MSE %', 'WST v1 vs MSE %'], FX.vsel, { size: 14 }));
c.push(new Paragraph({ spacing: { after: 100 }, children: [] }));
c.push(P(`The validation-selected variant is better than MSE in all ${FX.summ.n} settings (average ${FX.summ.pick.toFixed(1)} % versus ${FX.summ.wst.toFixed(1)} % when always using WST v1), and on ETTm1 it chooses Spectral-WST (−1.1 %). It picks the hindsight-best variant in only ${FX.summ.match} of ${FX.summ.n} settings.`));
c.push(H2('Limits of this section'));
c.push(P('The ETTm1 study uses one backbone (DLinear), three seeds and one horizon; the diagnosis is partial and the explanation for Spectral-WST’s success is a hypothesis. The validation-selection rule was evaluated post hoc on settings that were also used to develop the variants, so its −6 % average is optimistic until it is confirmed on new datasets. It still does not beat FreDF-style on ETTm1 (0.3393 versus 0.3391, a tie).'));

const doc = new Document({ numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  styles: { default: { document: { run: { font: FONT, size: 22 } } } },
  sections: [{ properties: { page: { size: { width: A4W, height: A4H }, margin: { top: MARG, bottom: MARG, left: MARG, right: MARG } } }, footers: { default: footer }, children: c }] });
Packer.toBuffer(doc).then(b => { fs.writeFileSync('/mnt/user-data/outputs/Phase2_ARST_Novelty_Theory_Results.docx', b); console.log('written'); });
