const fs = require('fs');
const PD = JSON.parse(fs.readFileSync('paper_data.json', 'utf8'));
const EQS = JSON.parse(fs.readFileSync('paper/eq/sizes.json', 'utf8'));
const X = PD.ext, FX = PD.fix;
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType,
  HeadingLevel, Footer, Header, PageNumber, BorderStyle, VerticalAlign, ImageRun, LevelFormat, ExternalHyperlink, Tab, TabStopType,
} = require('docx');
const FONT = 'Times New Roman';
const A4W = 11906, A4H = 16838, MARG = 1300, CW = A4W - 2 * MARG;     // content width in DXA

function runs(text, base = {}) {
  const out = []; const re = /(\*\*[^*]+\*\*|\{i:[^}]+\}|_\{[^}]+\}|\^\{[^}]+\}|\^\([^)]*\)|_[A-Za-z0-9εν]{1,4}(?![A-Za-z0-9_]|\\.[a-z]))/g; let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ ...base, text: text.slice(last, m.index), font: FONT }));
    const t = m[0];
    if (t.startsWith('**')) out.push(new TextRun({ ...base, text: t.slice(2, -2), bold: true, font: FONT }));
    else if (t.startsWith('{i:')) out.push(new TextRun({ ...base, text: t.slice(3, -1), italics: true, font: FONT }));
    else if (t[0] === '_') out.push(new TextRun({ ...base, text: t[1] === '{' ? t.slice(2, -1) : t.slice(1), subScript: true, font: FONT }));
    else out.push(new TextRun({ ...base, text: t[1] === '{' ? t.slice(2, -1) : t.slice(1), superScript: true, font: FONT }));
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

const hb = { style: BorderStyle.SINGLE, size: 8, color: '000000' }, nb = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
const borders = { top: nb, bottom: nb, left: nb, right: nb };
function cell(text, w, o = {}) {
  const bd = { top: o.top || nb, bottom: o.bottom || nb, left: nb, right: nb };
  return new TableCell({ width: { size: w, type: WidthType.DXA }, borders: bd, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 40, bottom: 40, left: 70, right: 70 },
    children: [new Paragraph({ alignment: o.align || AlignmentType.CENTER, spacing: { after: 10, line: 235 }, children: runs(text, { size: o.size || 18, bold: o.bold }) })] });
}
function table(cols, header, rows, o = {}) {
  const total = cols.reduce((a, b) => a + b, 0); const thin = { style: BorderStyle.SINGLE, size: 4, color: '000000' };
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: cols, rows: [
    new TableRow({ tableHeader: true, cantSplit: true, children: header.map((h, i) => cell(h, cols[i], { bold: true, size: o.size, top: hb, bottom: thin, align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER })) }),
    ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => {
      const bold = c && typeof c === 'object' ? c.bold : false; const txt = c && typeof c === 'object' ? c.t : c;
      return cell(txt, cols[i], { size: o.size, bold, bottom: ri === rows.length - 1 ? hb : undefined, align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER });
    }) })) ] });
}
function fig(name, widthPx) {
  const [w, h] = PD.figs[name];
  return new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 100, after: 20 },
    children: [new ImageRun({ type: 'png', data: fs.readFileSync(`figs/${name}.png`), transformation: { width: widthPx, height: Math.round(widthPx * h / w) }, altText: { title: name, description: name, name } })] });
}
function eqn(id, num) {
  const [w, h] = EQS[id]; const s = 0.78 * 96 / 300;
  return new Paragraph({ tabStops: [{ type: TabStopType.CENTER, position: Math.round(CW / 2) }, { type: TabStopType.RIGHT, position: CW }], spacing: { before: 80, after: 120 }, keepLines: true,
    children: [new TextRun({ children: [new Tab()] }), new ImageRun({ type: 'png', data: fs.readFileSync(`paper/eq/${id}.png`), transformation: { width: Math.round(w * s), height: Math.round(h * s) }, altText: { title: id, description: 'equation ' + num, name: id } }), new TextRun({ children: [new Tab(), `(${num})`], size: 22, font: FONT })] });
}
const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: 'Page ', size: 18, font: FONT }), new TextRun({ children: [PageNumber.CURRENT], size: 18, font: FONT })] })] });

const nm = s => String(s).replace('ARST p=2, ν ≥ 10', 'WST-AR(2), ν ≥ 10').replace('ARST p=2 + 1.0·MSE', 'WST-AR(2) + 1.0·MSE').replace('ARST p=2 + 0.3·MSE', 'WST-AR(2) + 0.3·MSE')
  .replace('ARST p=8 (ours, v3)', 'WST-AR(8)').replace('ARST p=8', 'WST-AR(8)').replace('ARST p=2', 'WST-AR(2)').replace('Spectral-WST (ours, v2)', 'WST-S').replace('Spectral-WST', 'WST-S')
  .replace('WST (ours, v1)', 'WST').replace('WST v1', 'WST').replace('FreDF-style', 'FreDF').replace('wst_base', 'WST').replace('wst_spec', 'WST-S').replace('ar_t2', 'WST-AR(2)');
const c = [];
const title = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 120, line: 300 }, children: [new TextRun({ text: t, bold: true, size: 36, font: FONT })] });
const centre = (t, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: o.after ?? 40 }, children: runs(t, { size: o.size || 22, italics: o.italics }) });
const NUM = t => t;
// ------------------------------------------------------------------ title block
c.push(title('Whitened Student-t Losses for Multi-Step Time-Series Forecasting: Learned Covariance Structure with Robustness Guarantees'));
c.push(centre('Aafreen Zahra Kazmi, [Co-author 2], [Co-author 3]', { size: 24, after: 40 }));
c.push(centre('Department of Artificial Intelligence, FAST National University of Computer and Emerging Sciences (FAST-NUCES), MAI-1B', { size: 20, after: 20 }));
c.push(centre('Course project: Mathematical Foundations for AI  |  Initial version (v0.1), November 2026  |  Not peer reviewed', { size: 20, after: 200 }));
// ------------------------------------------------------------------ abstract
c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: 'Abstract', bold: true, size: 24, font: FONT })] }));
c.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { left: 500, right: 500 }, spacing: { after: 100, line: 252 }, children: runs(
  'Multi-step forecasting models are usually trained with the mean squared error (MSE), which is the Gaussian maximum-likelihood loss only if the H forecast errors are independent and equally scaled. Real forecast residuals are strongly autocorrelated and heavy-tailed. We study a family of training losses that learns the covariance of the forecast-error vector and replaces the Gaussian by a multivariate Student-t likelihood. The family has three members with increasing structure: WST (full Cholesky factor), WST-S (circulant, spectral eigenvalues) and WST-AR(p) (a stationary AR(p) process parameterised by partial autocorrelations, with only p + 1 parameters). We prove that the loss is the exact Student-t negative log-likelihood with the Gaussian loss as its limit, that label outliers have bounded and redescending influence, that the AR whitening is the exact inverse Cholesky factor of the AR(p) covariance, and we quantify the parameter cost of the covariance model. On ETTh1 and ETTh2 with DLinear and MLP backbones, five seeds, and clean and label-contaminated training, the Student-t family lowers test MSE by about 5 % compared with MSE in all 40 paired comparisons and by 1.1–1.7 % compared with a FreDF-style loss; the gain grows with the horizon on ETTh2 (up to 14 % at H = 336). An AR(2) covariance with three parameters per channel matches the full covariance with 4,656. The approach is not universal: on ETTm1 the full-covariance and AR variants are worse than MSE, while the spectral variant and a validation-based choice among the three members are not. All baselines are our own simplified re-implementations, and novelty relative to the literature has not been formally verified.', { size: 20 }) }));
c.push(new Paragraph({ alignment: AlignmentType.LEFT, indent: { left: 500, right: 500 }, spacing: { after: 160 }, children: runs('**Keywords:** time-series forecasting; loss function design; Student-t likelihood; learned covariance; robust statistics; Whittle likelihood; autoregressive errors.', { size: 20 }) }));

// ------------------------------------------------------------------ 1 Introduction
c.push(H1('1  Introduction'));
c.push(P('Deep forecasting models map a window of past observations to the next H values, and almost all of them are trained with the mean squared error. MSE treats the H outputs as independent, identically scaled Gaussian errors. Two properties of real forecast residuals contradict this assumption. First, errors at neighbouring horizons are strongly correlated: on ETTh1 the mean absolute off-diagonal correlation of the residuals of a trained DLinear model is 0.21, and on ETTh2 it is 0.42 (Section 6.6). A loss that adds H squared errors counts the same information many times and ignores the dependence structure. Second, the residuals are heavy-tailed (excess kurtosis around 7–9), so a few windows with large errors dominate the gradient of an MSE objective.'));
c.push(P('A recent line of work therefore changes the training objective rather than the network. FreDF [3] aligns forecasts and labels in the Fourier domain, Time-o1 [4] aligns them along orthogonal label components, DistDF [5] aligns joint distributions with a Wasserstein-type discrepancy, and Quadratic Direct Forecast [6] learns a weighting matrix for the multi-step errors. These objectives are mostly motivated empirically, or they treat the dependence among errors without addressing outliers.'));
c.push(P('We take the statistical view seriously. If the horizon residual r ∈ ℝᴴ is modelled by a multivariate Student-t distribution with a learned scale matrix Σ, then training with the corresponding negative log-likelihood simultaneously whitens the residual (handling correlation) and down-weights large errors (handling heavy tails), and both effects have closed-form, provable properties. The difficulty is the covariance model: a full Σ has H(H + 1)/2 = 4,656 parameters per channel for H = 96. We therefore study three parameterisations of Σ with decreasing numbers of parameters.'));
c.push(P('**Contributions.**', { after: 40, keepNext: true }));
c.push(BUL('**A family of whitened Student-t (WST) losses** for multi-step forecasting with a learned horizon covariance and learned degrees of freedom: WST (full Cholesky factor), WST-S (spectral/circulant, 49 parameters) and WST-AR(p) (stationary AR(p) via partial autocorrelations, p + 1 parameters).'));
c.push(BUL('**Theory** (Section 5, proofs in Appendix A): the loss is the exact Student-t likelihood and converges to the Gaussian loss as ν → ∞; label outliers have bounded and, for gross outliers, vanishing influence on the learned predictor, with an explicit first-order bias formula; the learned scale is Fisher-consistent and each step is a reweighted least-squares majorisation; the AR(p) whitening is the exact inverse Cholesky factor of the AR(p) covariance; and the statistical cost of the covariance model follows a d/(2n) law.'));
c.push(BUL('**An empirical study with paired seeds** against MSE and three recent alignment losses on ETTh1/ETTh2, with ablations, a fixed-training-budget control, longer horizons (192 and 336), and a documented failure case (ETTm1), together with a simple remedy: choosing among the three covariance models by validation MSE.'));
c.push(BUL('**An open implementation** in JAX with Colab notebooks that reproduce the baselines and the new variants.'));
c.push(P('We state the limits of the evidence plainly in Section 7: two datasets in the main study, two backbones, our own simplified re-implementations of the baselines, and no formal novelty search beyond the works cited in Section 2.'));

// ------------------------------------------------------------------ 2 Related work
c.push(H1('2  Related Work'));
c.push(P('{i:Training objectives for forecasting.} FreDF [3] replaces or augments the time-domain loss with an ℓ₁ loss on the Fourier transform of forecast and label; Time-o1 [4] projects labels onto the leading principal components of the label sequences and aligns the forecast there; DistDF [5] minimises a Bures–Wasserstein bound on the divergence between the joint distribution of history and forecast and that of history and label. Quadratic Direct Forecast (QDF) [6] learns a positive-definite weight matrix, parameterised by a Cholesky factor with softplus diagonal, for the multi-step error, using a bilevel training scheme. Our WST family is closest to QDF: both learn the horizon covariance, but we use the full likelihood (including the log-determinant, Section 5), a Student-t instead of a Gaussian, and structured covariance models with a handful of parameters.'));
c.push(P('{i:Autocorrelated errors.} Correcting for autocorrelated errors is classical in econometrics (Cochrane–Orcutt [9], Prais–Winsten [10]). In neural time-series models, Sun et al. [8] learn an AR(1) coefficient jointly with the network for one-step forecasting under Gaussian errors, and Zheng and Sun [7] model correlated errors in multivariate probabilistic forecasts with a Gaussian low-rank-plus-diagonal covariance. We differ in the horizon-wise multi-step setting, the AR(p) order with an unconstrained partial-autocorrelation parameterisation [19, 20], the exact initial-value likelihood, and the Student-t error model.'));
c.push(P('{i:Robust losses.} Huber [11] introduced bounded-influence estimation, and the multivariate t distribution is a standard robust model with an EM interpretation and a characteristic fixed-point equation for the scale matrix [12, 13]. Influence functions and gross-error sensitivity are treated in [14]. We use these tools to analyse a loss whose scale matrix is learned jointly with a neural predictor.'));
c.push(P('{i:Spectral likelihoods.} For stationary processes, the Gaussian likelihood is approximated by the Whittle likelihood [15], whose relation to the exact likelihood is analysed in [16]. Our WST-S variant uses the Whittle form (a circulant covariance with learned eigenvalues) inside a Student-t loss; to our knowledge, per-frequency learned scales have not been used in this way for training forecasting networks, but we have not exhaustively searched the literature.'));

// ------------------------------------------------------------------ 3 Problem setting
c.push(H1('3  Problem Setting and Notation'));
c.push(P('A multivariate series with C channels is observed up to time t. A forecasting model f_β maps the last L = 96 observations of one channel to a forecast ŷ ∈ ℝᴴ of its next H values (channel-independent forecasting, as in [1]); parameters β are shared across channels. The residual is r = y − ŷ. The standard objective is'));
c.push(eqn('e1', 1));
c.push(P('which equals, up to constants, the negative log-likelihood of r under N(0, σ²I). Throughout, Σ ≻ 0 denotes a scale matrix, L its lower-triangular Cholesky factor with positive diagonal, δ = rᵀΣ⁻¹r = ‖z‖² the squared Mahalanobis norm, and ν > 2 the degrees of freedom (so the covariance ν/(ν − 2)·Σ exists). Each channel c has its own covariance parameters, which are trained jointly with β and discarded after training; only β is used at test time.'));

// ------------------------------------------------------------------ 4 Method
c.push(H1('4  Method'));
c.push(H2('4.1  The whitened Student-t loss'));
c.push(P('Let Σ = LLᵀ and z = L⁻¹r:'));
c.push(eqn('e2', 2));
c.push(P('Whitening decorrelates r if r ~ (0, Σ). The Gaussian version of the loss is the negative log-likelihood'));
c.push(eqn('e3', 3));
c.push(P('and the proposed Student-t version, with learned ν = 2.05 + softplus(η), is'));
c.push(eqn('e4', 4));
c.push(P('(the constant (H/2) log π is dropped). Theorem 1 shows that (4) is the exact negative log-likelihood of a multivariate t distribution and that (3) is its limit for ν → ∞. We call (4) with a free lower-triangular L the **WST loss**; with a free diagonal or a scalar L it is used only in the ablation (Section 6.3). The WG loss denotes (3).'));
c.push(H2('4.2  Spectral covariance (WST-S)'));
c.push(P('If the residual process is approximately stationary, its covariance is nearly circulant and is diagonalised by the discrete Fourier transform. With R the orthonormal real FFT of r and learned eigenvalues λ_k = softplus(θ_k) + 10⁻², k = 0, …, H/2,'));
c.push(eqn('e5', 5));
c.push(P('where w_k = 2 except w₀ = w_{H/2} = 1. The model has H/2 + 1 = 49 parameters per channel, and whitening is an element-wise division in frequency space. The expressions are inserted into the Student-t loss (4) in place of ‖z‖² and Σ log L_ii. The circulant model assumes wrap-around correlation and is therefore an approximation for a window of H = 96 steps (Section 5.4).'));
c.push(H2('4.3  Autoregressive covariance (WST-AR(p))'));
c.push(P('Model the residual as a zero-mean stationary AR(p) process with marginal variance v₀ and partial autocorrelations κ_j = 0.999·tanh(θ_j), j = 1, …, p. The Durbin–Levinson recursions [17, 18] give predictors φ^(m) and prediction variances v_m:'));
c.push(eqn('e6', 6));
c.push(P('With m_t = min(t − 1, p), the normalised innovations and the log-determinant are'));
c.push(eqn('e7', 7));
c.push(P('and the loss is (4) with these z and log-determinant. Because every κ ∈ (−1, 1)ᵖ corresponds to exactly one stationary AR(p) process [19, 20], the tanh map needs no constraints. The whitening matrix L⁻¹ is banded with bandwidth p, so Σ⁻¹ is a p-banded matrix. Each channel has p + 1 parameters (κ₁, …, κ_p, v₀).'));
c.push(H2('4.4  Parameter counts and training'));
c.push(table([2900, 2000, 2000, CW - 6900], ['Covariance model', 'Parameters / channel', 'H = 96', 'Whitening cost'], [
  ['Full Cholesky (WST)', 'H(H + 1)/2', '4,656', 'O(H²) triangular solve'],
  ['Circulant (WST-S)', 'H/2 + 1', '49', 'O(H log H) FFT'],
  ['AR(p) (WST-AR(p))', 'p + 1', '3 (p = 2), 9 (p = 8)', 'O(pH) filter'],
  ['Diagonal / scalar (ablation)', 'H / 1', '96 / 1', 'O(H)'],
], { size: 18 }));
c.push(CAP('Table 1. Covariance models. Our reference implementation uses a dense H × H whitening matrix for all models, so the listed costs are those of a specialised implementation, not of ours.'));
c.push(P('The loss parameters (Cholesky entries, eigenvalues, κ, v₀, η) are initialised so that Σ = I and ν ≈ 10, and are trained with Adam [22] jointly with the network. The parameters have a learning rate of 3·10⁻³ and the network 10⁻³; none of these values is tuned per model or dataset. The order p = 8 for WST-AR was fixed before the experiments; p = 2, 4 and 16 are ablations.'));
// ------------------------------------------------------------------ 5 Theory
c.push(H1('5  Theoretical Analysis'));
c.push(P('All statements below are proved in Appendix A and were checked numerically (finite-difference gradients, Monte-Carlo simulation, and comparison against exact Cholesky factors). Assumptions are stated explicitly because several of them matter for how far the results can be pushed.'));
c.push(H2('5.1  Likelihood interpretation'));
c.push(P('**Theorem 1 (exact likelihood and Gaussian limit).** Let r follow the multivariate t distribution with ν degrees of freedom, location 0 and scale matrix Σ = LLᵀ. Then (4) equals −(1/H) log p(r) up to the constant (H/2) log π/H, and it can be written as a scale mixture r | s ~ N(0, Σ/s), s ~ Gamma(ν/2, ν/2). As ν → ∞, ℓ_T − ℓ_G → (log 2)/2 per horizon step with the dropped π constant, so the gradients of the two losses coincide in the limit. The Gaussian loss is therefore a special case, and the learned ν is a data-driven interpolation between robust and Gaussian behaviour.'));
c.push(H2('5.2  Bounded and redescending influence'));
c.push(P('Write ρ_T(z) = ((ν + H)/2) log(1 + ‖z‖²/ν) for the data-dependent part of (4).'));
c.push(P('**Theorem 2 (bounded gradient).** The gradient of ρ_T satisfies'));
c.push(eqn('e8', 8));
c.push(P('The gradient norm increases up to ‖z‖ = √ν and then decreases to zero (redescending), whereas the gradient of the Gaussian loss, ‖z‖, grows without bound. With respect to the raw residual the bound scales as 1/σ_min(L), so a larger learned scale tolerates larger raw errors before the loss saturates.'));
c.push(P('**Theorem 3 (influence of label contamination).** Let the training distribution be P_ε = (1 − ε)P₀ + εδ_{(x₀,y₀)} and let β(P_ε) be the minimiser of the expected loss with Σ held at its population value. Under standard regularity conditions and a positive-definite Hessian M at β₀,'));
c.push(eqn('e10', 9));
c.push(P('with J = ∂ŷ/∂β. For the WST loss the influence ψ is bounded by Theorem 2 and tends to zero for gross outliers ‖z‖ → ∞, whereas for MSE it grows linearly with the outlier size. The positive-definiteness assumption on M is an assumption: the Student-t loss is non-convex, so the statement is local, around a minimiser.'));
c.push(H2('5.3  The learned scale: Fisher consistency, majorisation, non-collapse'));
c.push(P('**Theorem 4.** (a) At a stationary point in Σ, with ν fixed, the scale matrix satisfies'));
c.push(eqn('e9', 10));
c.push(P('i.e. a reweighted sample covariance in which each residual is down-weighted by (ν + H)/(ν + δ). This is the classical fixed-point equation for the multivariate-t scale [12, 13], and it is Fisher-consistent when the residuals are t-distributed. (b) Because log is concave, the loss is majorised at the current iterate by a weighted least-squares loss with the weights above, so each alternating update (weights, then Σ and β) does not increase the loss. (c) The log-determinant term Σ log L_ii prevents the trivial solution L → ∞ that would drive the quadratic term to zero. A loss that learns a weight matrix for the quadratic term without this term has no lower bound in this respect and needs a bilevel scheme [6].'));
c.push(H2('5.4  Structure of the covariance models'));
c.push(P('**Proposition 5 (AR whitening is exact).** Let r follow a zero-mean stationary Gaussian AR(p) process. Then the lower-triangular matrix L⁻¹ whose t-th row contains the coefficients in (7) is the exact inverse Cholesky factor of the covariance of (r₁, …, r_H), including the first p steps, and (7) gives its exact log-determinant. The precision matrix Σ⁻¹ = L⁻ᵀL⁻¹ is p-banded. Hence the AR whitening is not an approximation of the full model; it is a restriction of it to p + 1 parameters.'));
c.push(P('**Proposition 6 (spectral approximation).** For the circulant model (5), the loss equals the exact negative log-likelihood for a Gaussian process whose covariance is circulant. For a stationary process with summable autocovariance, the circulant covariance with the same spectral density is close to the Toeplitz covariance for large H in the sense of Szegő-type results, which motivates the approximation for moderate H but not for very short windows [15, 16]; we did not quantify the error for H = 96.'));
c.push(H2('5.5  Statistical cost of the covariance model'));
c.push(P('**Proposition 7 (d/(2n) law).** If the model is well specified with d free covariance parameters and the n training residual vectors were independent, the expected Kullback–Leibler divergence between the true and the fitted distribution is'));
c.push(eqn('e11', 11));
c.push(P('to first order [21]. Applied to one channel with H = 96, a full covariance has d = 4,656 whereas an AR(2) has d = 3, and the cost of the full model exceeds that of the AR model by a factor of about 1,500. Because sliding windows overlap, the effective n is smaller than the number of windows, so the formula is only a guide to the relative cost of the models and not a numerical prediction of the test error.'));
c.push(P('**Remark (correction).** One may expect that, for a linear predictor, learning a full Σ is equivalent to least squares, since generalised least squares equals ordinary least squares when all equations share the same regressors and Σ. This does not apply here: DLinear shares its weights across channels while Σ_c differs by channel, so the equivalence fails, and we do not claim it.'));

// ------------------------------------------------------------------ 6 Experiments
c.push(H1('6  Experiments'));
c.push(H2('6.1  Setup'));
c.push(P('{i:Data.} ETTh1 and ETTh2 (7 channels, hourly), with the standard 8,640 / 2,880 / 2,880 split into training, validation and test windows, standardised with training statistics; the extended study adds ETTm1 (15-minute data, four times as many samples per split) [2]. {i:Task.} Input length 96; horizon H = 96 in the main study and H = 192 and 336 in the extension. {i:Backbones.} DLinear [1] (moving-average kernel 25, trend and seasonal linear maps) and an MLP (one hidden layer with 256 GELU units plus a linear skip connection); both are channel-independent. {i:Training.} Adam, batch size 32, learning rate 10⁻³ for the network and 3·10⁻³ for loss parameters, up to 15 epochs with early stopping (patience 3) on validation MSE. {i:Contamination.} In the contaminated setting 10 % of the training windows receive additive N(0, 3²) label noise; validation and test sets are clean. {i:Seeds.} Five seeds in the main study, three in the extension; paired comparisons use the same seed, data order and initialisation. {i:Metric.} Test MSE on standardised data, reported as mean ± standard deviation over seeds. All code is JAX 0.12 with optax on CPU.'));
c.push(P('{i:Baselines.} MSE (direct forecast); FreDF-style (α = 0.8 mix of time and orthonormal-FFT ℓ₁ loss); Time-o1-style (α = 0.8, K = 48 leading label components); DistDF-style (γ = 0.1, ridge 10⁻³). The last three are our own simplified re-implementations of [3, 4, 5], written from the published descriptions; the numbers should not be compared with those in the original papers, and the suffix “-style” is used for this reason. Hyper-parameters of the baselines are the ones given above and were not tuned.'));
c.push(H2('6.2  Main results'));
const mainCols = [1700, ...Array(8).fill(950)];
c.push(table(mainCols, ['Setting', 'MSE', 'FreDF', 'Time-o1', 'DistDF', 'WG', 'WST', 'WST-S', 'WST-AR(2)'], PD.main.map(r => r.map((x, i) => i === 0 ? x.replace('contam', 'contam.').replace('clean · ', 'clean ').replace('contam. · ', 'contam. ') : x)), { size: 16 }));
c.push(CAP('Table 2. Test MSE, H = 96, mean over five seeds (bold: best per row). WG = Gaussian whitened loss (3); WST-S = spectral; WST-AR(2) = AR(2) with ν free.'));
c.push(P('In every setting the best loss is one of the whitened variants. Compared with MSE, the WST, WST-S and WST-AR(2) losses reduce the test MSE by about 2 % (ETTh1 MLP) to 10.5 % (ETTh2 DLinear, contaminated); compared with FreDF-style the margins are smaller (about 0.5–3 %) but have the same sign in all eight settings. The Gaussian WG loss is competitive on ETTh1 but unstable on ETTh2 (10.6 % worse than MSE on ETTh2 DLinear, clean; see also Section 6.4). Time-o1-style and DistDF-style are within about ±1 % of MSE in most settings.'));
c.push(fig('fig3_test_mse_clean', 520));
c.push(CAP('Figure 1. Test MSE of all losses in the clean setting (error bars: standard deviation over five seeds).'));
c.push(P('Table 3 summarises paired comparisons. A pair is one seed in one of the eight settings (n = 40). WST-S and WST-AR beat MSE in 40 of 40 pairs. Against FreDF-style, 38–39 of 40 pairs are in favour of the new losses. Differences among the three covariance models are small: WST-AR(2) is 0.31 % better than WST (p = 0.017, uncorrected for the multiple comparisons in the table, and not significant after correction), and WST-S is not significantly different from WST. We therefore do not claim an accuracy ordering of the three models; the evidence supports only that the structured models lose nothing relative to the 4,656-parameter model.'));
c.push(table([2000, 2000, 1100, 1000, 1100, 800, CW - 8000], ['Method', 'Compared with', 'Mean Δ (%)', 'Cells', 'Seeds', 'p', 'Best / worst cell (%)'],
  PD.paired5.filter(r => !r[0].includes('p=8') || r[1] === 'MSE').map(r => [nm(r[0]), nm(r[1]), r[2], `${r[3]}/${r[4]}`, `${r[5]}/${r[6]}`, r[7] === '0' ? '<0.001' : r[7], `${r[8]} / ${r[9]}`]), { size: 16 }));
c.push(CAP('Table 3. Paired comparison of test MSE (negative Δ: first method better). Cells: settings in which the mean is better; Seeds: paired seeds in which the first method is better; p: two-sided Wilcoxon signed-rank test over the 40 pairs; last column: best / worst setting. WST-AR(8) is shown against MSE only.'));
c.push(H2('6.3  Ablation: which part of the loss matters'));
c.push(table([3000, 1576, 1576, 1577, 1577], ['Loss (H = 96, clean)', 'ETTh1 DLinear', 'ETTh1 MLP', 'ETTh2 DLinear', 'ETTh2 MLP'],
  PD.ablation.map(r => [r.loss.replace('Student-t, full Σ (WST-Loss)', 'Student-t, full Σ (WST)'), ...r.cells]), { size: 16 }));
c.push(CAP('Table 4. Ablation of the covariance model within the Student-t loss (five seeds).'));
c.push(P('On ETTh2 almost all of the gain comes from replacing the Gaussian by the Student-t loss: an isotropic Σ already reduces the MSE of DLinear from 0.3211 to 0.2953, and the full Σ adds 0.004. On ETTh1 the opposite holds: the diagonal model is 0.3814 and the full model 0.3771, so the correlation structure matters there. On ETTh2 MLP a diagonal Σ is slightly better than the full one (0.2852 vs 0.2869). The two components are therefore complementary, and neither dominates on every dataset.'));
c.push(H2('6.4  Fixed training budget and stability'));
c.push(P('Early stopping on validation MSE favours losses whose validation curves are similar to MSE (Section 6.6). To check that the ranking is not an artefact of the stopping rule, all losses were trained for the same fixed number of epochs and evaluated at the last epoch.'));
c.push(table([3000, 1576, 1576, 1577, 1577], ['Loss (last epoch)', 'ETTh1 DLinear', 'ETTh1 MLP', 'ETTh2 DLinear', 'ETTh2 MLP'],
  PD.fixed.map(r => [nm(r.loss).replace(' (ours)', '').replace('-Loss', '').replace('MSE (DF)', 'MSE').replace('-style', ''), ...r.cells.map((x, i) => ({ t: x, bold: r.bold[i] }))]), { size: 16 }));
c.push(CAP('Table 5. Fixed-budget control (mean ± sd over seeds; bold: best in column).'));
c.push(P('The gap between the Student-t loss and the baselines narrows (for example FreDF-style 0.3817 versus WST 0.3773 on ETTh1 DLinear) but the WST loss is best in three of four columns, and the baselines remain within about 1–2 % on ETTh1. The Gaussian WG loss diverges on ETTh2 (mean test MSE 26.2 and 1.72), which supports the role of the heavy-tailed likelihood as a stabiliser and not only a robustifier. The MSE baseline on ETTh2 DLinear also has a large seed variance (± 0.024); part of the gain on ETTh2 is thus a gain in stability.'));
c.push(H2('6.5  Longer horizons and a different dataset'));
c.push(table([2300, 1000, 1000, 1000, 1000, CW - 6300], ['Setting', 'MSE', 'FreDF', 'WST', 'WST-S', 'WST-AR(2)'],
  X.rows.map(r => r.map((x, i) => i === 0 ? x.replace(/ · /g, ' ') : x)), { size: 16 }));
c.push(CAP('Table 6. Extended validation, test MSE (mean over three seeds, clean training; bold: best per row). The last row is ETTm1 at H = 96.'));
c.push(P('Over the nine extended settings (Table 6) the spectral model beats MSE by 6.85 % on average (27 of 27 pairs) and the Student-t family 5.6–6.0 %, with the largest gains for ETTh2 DLinear at H = 336 (−21 % to −23 %), where the MSE baseline is itself unstable (0.5453 ± 0.0242). The advantage over FreDF-style is 2.5–3.9 % on average. The gain generally increases with the horizon, as expected when the number of correlated outputs grows. The last row is the exception discussed next.'));
c.push(fig('fig10_extended_validation', 520));
c.push(CAP('Figure 2. Relative change of test MSE with respect to MSE as a function of the horizon (extended study).'));
c.push(H2('6.6  A failure case and its diagnosis'));
c.push(P('On ETTm1 at H = 96 with DLinear, WST is 1.9 % and WST-AR(2) 1.6 % worse than MSE, whereas WST-S (0.3393) is as good as FreDF-style (0.3391). We tried the following changes, each with three seeds (Table 7): a smaller learning rate, a warm-up phase in which only the network is trained, a lower bound of 10 on ν, and the addition of an MSE term to the loss. None of them made WST or WST-AR better than MSE; the MSE anchor reduced the loss of accuracy to 0.3 % and the other changes either left the gap unchanged or made it worse.'));
c.push(table([2900, 2400, 2200, CW - 7500], ['Change', 'Loss', 'Test MSE', 'Δ vs MSE (%)'],
  FX.fix.map(r => [r[0].replace('Reference (lr 1e-3, no change)', 'Reference (3 seeds)'), nm(r[1]), r[2], r[3]]), { size: 16 }));
c.push(CAP('Table 7. ETTm1, H = 96, DLinear: attempts to fix the loss. A positive Δ means worse than the MSE reference (0.3432). Rows with ± are means over three seeds; reference rows are the earlier runs.'));
c.push(P('Three diagnostics clarify what happens, and none of them shows the cause: (i) the learned degrees of freedom end at 2.4–3.9 and are still decreasing when training stops, so the likelihood is far from the Gaussian regime in all datasets (Figure 3); (ii) the learned covariance does not reduce the correlation of the {i:raw} residuals (mean absolute off-diagonal correlation 0.213 for MSE and 0.215 for WST on ETTh1, 0.415 versus 0.442 on ETTh2), although the whitened residuals have correlation of about 0.02 (Figure 4); the model therefore makes the residuals appear uncorrelated in whitened coordinates without changing the forecast errors, and the benefits of the loss are mostly through weighting of the gradient and not through improved dependence structure of the predictions; (iii) validation MSE ranks the losses in a different order from test MSE on ETTh1 (validation 0.6526 for MSE versus 0.6723 for WST, test 0.3901 versus 0.3771), which makes early stopping on validation MSE inappropriate for losses that do not minimise MSE.'));
c.push(fig('fig5_learned_nu', 330));
c.push(CAP('Figure 3. Learned degrees of freedom ν during training.'));
c.push(fig('fig6_residual_correlation', 430));
c.push(CAP('Figure 4. Absolute off-diagonal correlation of the forecast residuals for raw (left) and whitened (right) residuals.'));
c.push(P('A practical remedy that exploits the complementarity of the three covariance models is to train all three and pick one by validation MSE. Over the 13 settings in which all three were trained, this rule beat MSE in all 13, with a mean reduction of 6.0 % versus 5.4 % for always using WST. It picked the model that is best on test in only 6 of 13 settings, and on ETTm1 it selected WST-S and gained 1.1 %. The rule was devised after seeing the ETTm1 results and used the same test data for reporting, so the figures are optimistic and should be confirmed on new datasets.'));

// ------------------------------------------------------------------ 7 Discussion
c.push(H1('7  Discussion and Limitations'));
c.push(P('{i:What is supported.} Across ETTh1 and ETTh2, two backbones, clean and contaminated labels, and horizons up to 336, learning a covariance and using a Student-t likelihood improves test MSE over MSE and over our re-implementations of recent alignment losses. The effect is larger for longer horizons, and the theory gives concrete reasons (bounded influence, a non-degenerate scale model) for the robustness benefit. A three-parameter AR(2) covariance matches the 4,656-parameter full covariance within noise.'));
c.push(P('{i:What is not supported.} (1) {i:Universality}: ETTm1 at H = 96 is a counter-example, and its cause is not identified. (2) {i:Mechanism}: Section 6.6 shows that the learned covariance does not make raw residuals less correlated, so we cannot claim that gains come from better modelling of dependence; the Student-t weighting appears to be the larger contribution on ETTh2, and the covariance on ETTh1. (3) {i:Strength of baselines}: our baselines are simplified and untuned; published implementations may be stronger. (4) {i:Scope}: three small datasets, two simple backbones and one input length; no comparison with state-of-the-art transformer models, probabilistic metrics or other domains. (5) {i:Theory}: the influence-function result is local and assumes a positive-definite Hessian; the d/(2n) law assumes a correct model and independent samples, and the circulant model is an approximation. (6) {i:Novelty}: the individual ingredients are standard (Section 2); the combination as a training loss for multi-step forecasting is, as far as we could determine, new, but we have not carried out a systematic literature search and the closest works [6, 7, 8] should be compared in detail.'));
c.push(P('{i:Future work.} Replicate on larger benchmarks (Weather, Electricity, Traffic) and with stronger backbones; tune the baselines as in their original papers; study why the covariance does not reduce raw-residual correlation, possibly by changing the training objective of the backbone through Σ; replace validation-MSE early stopping by validation likelihood; and compare against QDF [6] with identical backbones.'));

// ------------------------------------------------------------------ 8 Conclusion
c.push(H1('8  Conclusion'));
c.push(P('We proposed a family of whitened Student-t losses for multi-step forecasting with learned covariance of three levels of structure, proved their statistical and robustness properties, and showed on the ETT benchmarks that they improve MSE by about 5 % over the standard loss and by 1–4 % over a FreDF-style loss, with a gain that grows with horizon, with a three-parameter AR(2) matching a full covariance. The improvement is not universal, and a simple validation-based choice among the three models offers a partial remedy. The results are an initial study; their generality and the novelty of the construction must be confirmed on more datasets, stronger baselines and a systematic literature review.'));

// ------------------------------------------------------------------ Acknowledgements and references
c.push(H1('Acknowledgements'));
c.push(P('[To be completed: supervisor, course instructor, compute resources.]'));
c.push(H1('References'));
c.push(P('**Verification note.** The references were compiled from memory and from the arXiv listings consulted during the study; bibliographic details (year, venue, pages) have not all been checked against the original sources and must be verified before submission.', { size: 20 }));
const REFS = [
  'A. Zeng, M. Chen, L. Zhang, Q. Xu. Are transformers effective for time series forecasting? Proc. AAAI, 2023.',
  'H. Zhou et al. Informer: beyond efficient transformer for long sequence time-series forecasting. Proc. AAAI, 2021 (ETT datasets).',
  'H. Wang et al. FreDF: learning to forecast in the frequency domain. ICLR, 2025. [authors, venue to verify]',
  'Time-o1: time-series forecasting needs transformed label alignment. [authors, venue, year to verify]',
  'DistDF: time-series forecasting with joint-distribution alignment. [authors, venue, year to verify]',
  'Quadratic Direct Forecast for training multi-step forecasting models. arXiv:2511.00053, 2025. [authors to verify]',
  'Y. Zheng, Y. Sun. Multivariate probabilistic forecasting with correlated errors. arXiv:2402.01000, 2024. [title and authors to verify]',
  'Y. Sun, J. Lang, D. Boning. Correlated errors in neural networks for time series (AR(1) error correction). NeurIPS, 2021. [title to verify]',
  'D. Cochrane, G. H. Orcutt. Application of least squares regression to relationships containing autocorrelated error terms. J. Amer. Statist. Assoc. 44, 1949.',
  'S. J. Prais, C. B. Winsten. Trend estimators and serial correlation. Cowles Commission Discussion Paper, 1954.',
  'P. J. Huber. Robust estimation of a location parameter. Ann. Math. Statist. 35, 1964.',
  'K. L. Lange, R. J. A. Little, J. M. G. Taylor. Robust statistical modeling using the t distribution. J. Amer. Statist. Assoc. 84, 1989.',
  'J. T. Kent, D. E. Tyler, Y. Vardi. A curious likelihood identity for the multivariate t-distribution. Comm. Statist. Simulation Comput. 23, 1994.',
  'F. R. Hampel, E. M. Ronchetti, P. J. Rousseeuw, W. A. Stahel. Robust Statistics: The Approach Based on Influence Functions. Wiley, 1986.',
  'P. Whittle. Estimation and information in stationary time series. Arkiv för Matematik 2, 1953.',
  'J. C. Contreras-Cristán, E. Gutiérrez-Peña, S. G. Walker. A note on Whittle’s likelihood. Comm. Statist. Simulation Comput. 35, 2006.',
  'J. Durbin. The fitting of time-series models. Rev. Inst. Internat. Statist. 28, 1960.',
  'N. Levinson. The Wiener RMS error criterion in filter design and prediction. J. Math. Phys. 25, 1947.',
  'O. Barndorff-Nielsen, G. Schou. On the parametrization of autoregressive models by partial autocorrelations. J. Multivariate Anal. 3, 1973.',
  'J. F. Monahan. A note on enforcing stationarity in autoregressive-moving average models. Biometrika 71, 1984.',
  'H. Akaike. A new look at the statistical model identification. IEEE Trans. Automat. Control 19, 1974.',
  'D. P. Kingma, J. Ba. Adam: a method for stochastic optimization. ICLR, 2015.',
];
REFS.forEach((r, i) => c.push(new Paragraph({ alignment: AlignmentType.LEFT, indent: { left: 460, hanging: 460 }, spacing: { after: 50, line: 240 }, children: runs(`[${i + 1}]\t${r}`, { size: 19 }) })));

// ------------------------------------------------------------------ Appendices
c.push(new Paragraph({ children: [new TextRun({ text: '', break: 1 })], pageBreakBefore: true }));
c.push(H1('Appendix A  Proofs'));
c.push(P('**A.1 Theorem 1.** A multivariate t vector is r = Σ^{1/2} g / √s with g ~ N(0, I_H) and s ~ Gamma(ν/2, rate ν/2). Integrating the joint density over s gives p(r) = Γ((ν + H)/2) / (Γ(ν/2) (νπ)^{H/2} |Σ|^{1/2}) · (1 + δ/ν)^{−(ν+H)/2}, with δ = rᵀΣ⁻¹r. Taking −log and using log|Σ|^{1/2} = Σ log L_ii yields (4) up to the constant (H/2) log π. For fixed z, (ν + H)/2 · log(1 + ‖z‖²/ν) → ‖z‖²/2 as ν → ∞ together with the other ν-dependent terms, which converge, by Stirling’s formula, to a constant independent of z (the offset of (log 2)/2 per horizon step, once the dropped π term is accounted for). The z-dependent part is then that of (3).'));
c.push(P('**A.2 Theorem 2.** ∇_z ρ_T = (ν + H) z / (ν + ‖z‖²). The norm (ν + H) u / (ν + u²), u = ‖z‖, is maximal at u = √ν, where it equals (ν + H)/(2√ν), and tends to zero as u → ∞. With z = L⁻¹r, ∇_r ρ_T = L⁻ᵀ ∇_z ρ_T and ‖L⁻ᵀ v‖ ≤ ‖v‖/σ_min(L).'));
c.push(P('**A.3 Theorem 3.** The population loss minimiser satisfies the stationarity condition (1 − ε) E_{P₀}[ψ(β)] + ε ψ(x₀, y₀; β) = 0, with ψ = −Jᵀ L⁻ᵀ ∇_z ρ_T. Differentiating in ε at ε = 0 and using E_{P₀}[ψ(β₀)] = 0 gives dβ/dε = M⁻¹ ψ(x₀, y₀; β₀), where M = −E_{P₀}[∂ψ/∂β], assumed positive definite. The bound on ψ follows from Theorem 2 (‖J‖ and ‖L⁻¹‖ fixed). For MSE, ρ(z) = ‖z‖²/2 gives a gradient z of unbounded norm.'));
c.push(P('**A.4 Theorem 4.** (a) Differentiating (4) with respect to L, using ∂‖z‖²/∂Σ = −Σ⁻¹ r rᵀ Σ⁻¹ and ∂ log|Σ|/∂Σ = Σ⁻¹, gives the stationarity condition Σ⁻¹ = E[(ν + H) Σ⁻¹ r rᵀ Σ⁻¹ / (ν + δ)], and multiplying by Σ from both sides gives (10). (b) Since log is concave, log(1 + u) ≤ log(1 + u₀) + (u − u₀)/(1 + u₀), the quadratic surrogate is an upper bound that touches the loss at u₀, so alternating minimisation is monotone. (c) Scaling L by a > 0 scales z by 1/a and adds H log a to the log-determinant term; the loss then tends to +∞ both as a → ∞ (through H log a) and as a → 0 (through the quadratic term, for any r ≠ 0), so the minimum over the scale is attained at a finite value. Without the log-determinant term the loss decreases in a and its infimum is not attained.'));
c.push(P('**A.5 Proposition 5.** In the AR(p) model r_t = Σ_j φ_j r_{t−j} + e_t, e_t ~ N(0, v_p). For t > p the conditional distribution of r_t given its past is N(Σ_j φ_j r_{t−j}, v_p). For t ≤ p the conditional distribution is given by the Durbin–Levinson predictor of order t − 1 with variance v_{t−1}, because the autocovariances of the stationary process determine the same recursion. The joint density therefore factorises as Π_t N(r_t; ·, v_{m_t}), the t-th row of L⁻¹ contains the coefficients of the predictor and the normalisation 1/√v_{m_t}, and log|Σ| = Σ_t log v_{m_t}. The precision matrix is Σ⁻¹ = L⁻ᵀ L⁻¹, which has bandwidth p because L⁻¹ has bandwidth p.'));
c.push(P('**A.6 Propositions 6 and 7.** For (6), a circulant Σ = F* diag(λ) F, with F the unitary DFT, has ‖z‖² = Σ |R_k|²/λ_k and log|Σ| = Σ log λ_k; for real r the conjugate frequencies are combined into the weights w_k. (7) is the standard expansion of the expected KL divergence of the maximum-likelihood estimator, E[KL] = ½ tr(I(θ₀) Cov(θ̂)) + o(1/n) = d/(2n) + o(1/n) for a regular model with Fisher information I and Cov(θ̂) ≈ I⁻¹/n.'));
c.push(P('All statements above were additionally checked numerically (scripts verify_proofs.py, verify_new_theory.py, verify_ar.py in the code package).', { size: 20 }));

c.push(H1('Appendix B  Reproducibility'));
c.push(table([2800, CW - 2800], ['Item', 'Value'], [
  ['Software', 'JAX 0.12, optax 0.2.8, CPU; Python 3.x'],
  ['Data', 'ETTh1, ETTh2, ETTm1; split 8,640 / 2,880 / 2,880 (ETTm: ×4); standardised with training statistics'],
  ['Model sizes', 'DLinear (kernel 25); MLP (96 → 256 → H, GELU, linear skip)'],
  ['Optimiser', 'Adam, lr 10⁻³ (network), 3·10⁻³ (loss parameters), batch 32'],
  ['Stopping', '≤ 15 epochs, patience 3 on validation MSE (fixed-budget control: last epoch)'],
  ['Initialisation of loss', 'Σ = I, ν = 10 (ν = 2.05 + softplus(η))'],
  ['Contamination', '10 % of training windows, additive N(0, 3²) label noise'],
  ['Seeds', '5 (main study), 3 (extension and diagnostics)'],
  ['Code', 'ettlib.py (losses and training), run_*.py (experiments), Colab notebooks A (baseline) and B (updated)'],
], { size: 18 }));
c.push(CAP('Table B1. Experimental configuration.'));
c.push(H1('Appendix C  Validation-based selection of the covariance model'));
c.push(table([2300, 1700, 1700, 1700, CW - 7400], ['Setting', 'Selected', 'Test MSE (selected)', 'Test MSE (MSE)', 'Δ (%)'],
  FX.vsel.map(r => [r[0].replace(' dlinear', ' DLinear').replace(' mlp', ' MLP'), nm(r[1]), r[2], r[4], ((parseFloat(r[2]) / parseFloat(r[4]) - 1) * 100).toFixed(1)]), { size: 16 }));
c.push(CAP('Table C1. For each setting the covariance model (WST, WST-S, WST-AR(2)) with the lowest validation MSE is chosen; its test MSE is compared with MSE. The selection rule was defined after the ETTm1 results were known.'));
c.push(P('Mean change relative to MSE: −6.0 % with selection and −5.4 % with WST alone; the rule improves on MSE in 13 of 13 settings and coincides with the best model in hindsight in 6 of 13.', { size: 20 }));

// ------------------------------------------------------------------ assemble
const header = new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: 'Whitened Student-t Losses for Multi-Step Forecasting — Initial draft v0.1 (not peer reviewed)', size: 16, italics: true, font: FONT, color: '666666' })] })] });
const doc = new Document({
  creator: 'A. Z. Kazmi', title: 'Whitened Student-t Losses for Multi-Step Time-Series Forecasting',
  styles: { default: { document: { run: { font: FONT, size: 22 } } } },
  numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{ properties: { page: { size: { width: A4W, height: A4H }, margin: { top: 1300, bottom: 1200, left: MARG, right: MARG } } }, headers: { default: header }, footers: { default: footer }, children: c }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync('/mnt/user-data/outputs/Whitened_Student_t_Loss_Research_Paper_v0.1.docx', b); console.log('written'); });
