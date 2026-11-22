const fs = require('fs');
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
c.push(T('FORMULA PROVENANCE, NOVELTY CHECK AND PROOFS', 30), T('WST-Loss (whitened multivariate Student-t) and its spectral variant', 25));
c.push(P('Mathematical Foundations for AI — FAST-NUCES (MAI-1B). Purpose: (i) state honestly which parts of our loss are already in the literature and which part is our own combination, and (ii) give full proofs of every property claimed in the Phase II report, each checked numerically.', { align: AlignmentType.CENTER, after: 160 }));

c.push(H1('1. Short answer: is the formula ours or already published?'));
c.push(P('**The building blocks are all standard; the exact combination is, as far as this search shows, not published — but it is close to existing work, so it should be presented as an incremental, well-analysed combination, not as a brand-new loss.** Our search covered a limited number of queries (arXiv, publisher pages, Google-style search), so “not found” is not a proof of novelty and a proper novelty claim needs a longer review before submission.'));
const cw = [2500, 1500, CW - 4000]; 
c.push(table(cw, ['Component of our loss', 'Status', 'Where it already exists / what we found'], [
  ['Gaussian NLL with a learned lower-triangular Σ = LLᵀ (softplus diagonal) over the forecast horizon', { t: 'Exists', bold: true }, 'Quadratic Direct Forecast (QDF, arXiv 2511.00053) learns Σ by a Cholesky factor with softplus diagonal and the same ETT/input-96 protocol, with FreDF and Time-o1 as baselines. QDF uses a quadratic-form loss trained by a bilevel scheme; our WG-Loss is the end-to-end likelihood version, which includes the log-determinant. Autocorrelated-error likelihoods are also in Zheng et al. (Better Batch, PMLR 238, 2024, univariate) and Correlated Errors (arXiv 2402.01000, NeurIPS 2024, multivariate, Gaussian).'],
  ['Multivariate Student-t NLL, learned degrees of freedom ν', { t: 'Standard', bold: true }, 'Classical robust-statistics tool (Lange, Little & Taylor, JASA 1989; Kent, Tyler & Vardi 1994). Student-t NLL is also common as a univariate loss in probabilistic forecasting. Not invented by us.'],
  ['Student-t NLL with a learned full covariance across the forecast horizon as a point-forecast training loss', { t: 'Not found', bold: true }, 'The closest papers found (QDF, arXiv 2402.01000) are Gaussian; CvLoss (arXiv 2608.05742) is an ℓ1 graph penalty and explicitly “empirical rather than a theoretical consequence”. This combination is our WST-Loss. Unverified novelty.'],
  ['Spectral (circulant, Whittle-form) covariance with learned eigenvalues', { t: 'Exists (classical); use here not found', bold: true }, 'Whittle likelihood is classical; Subba Rao & Yang (Ann. Statist. 2021, arXiv 2001.06966) analyse its relation to the Gaussian likelihood. FreDF uses an unweighted ℓ1 Fourier loss. Using learned per-frequency weights inside a Student-t forecasting loss was not found.'],
  ['Bounded-influence / MM / consistency properties', { t: 'Standard theory', bold: true }, 'Our proofs below are elementary and the results are known in robust statistics; what is ours is the explicit constants for this loss and the checks against the code.'],
], { size: 16 }));
c.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
c.push(P('**Consequence for the paper.** Say: “We study a Student-t extension of likelihood-based learned-covariance losses (cf. QDF), together with a spectral parameterisation”, cite QDF and Correlated Errors as closest prior work, and do not claim that learning Σ over the horizon is new.'));
c.push(P('**Sources.**', { after: 40, keepNext: true }));
for (const [t, u] of [
  ['Quadratic Direct Forecast for Training Multi-Step Time-Series Forecast Models (arXiv 2511.00053)', 'https://arxiv.org/html/2511.00053'],
  ['Multivariate Probabilistic Time Series Forecasting with Correlated Errors (NeurIPS 2024, arXiv 2402.01000)', 'https://arxiv.org/html/2402.01000v4'],
  ['Better Batch for Deep Probabilistic Time Series Forecasting (PMLR 238, 2024)', 'https://proceedings.mlr.press/v238/zheng24a/zheng24a.pdf'],
  ['Multivariate Time Series Forecasting needs Cross Variable Loss (arXiv 2608.05742)', 'https://arxiv.org/html/2608.05742'],
  ['Reconciling the Gaussian and Whittle Likelihood (Annals of Statistics 2021, arXiv 2001.06966)', 'https://arxiv.org/pdf/2001.06966'],
]) c.push(new Paragraph({ numbering: { reference: 'bul', level: 0 }, spacing: { after: 50 }, children: [LINK(t, u)] }));
c.push(P('Lange–Little–Taylor (1989) and Kent–Tyler–Vardi (1994) are cited from general knowledge of the robust-statistics literature; their pages were not opened in this search.', { size: 18, after: 100 }));

c.push(H1('2. Notation'));
c.push(P('One channel, one window: residual r = y − ŷ ∈ ℝᴴ (H = 96). Scale matrix Σ = LLᵀ ≻ 0, z = L⁻¹r, δ = rᵀΣ⁻¹r = ‖z‖². The Student-t loss is ℓ_T(r; Σ, ν) = ((ν+H)/2) log(1+δ/ν) + ½ log|Σ| + log Γ(ν/2) − log Γ((ν+H)/2) + (H/2) log ν, and the Gaussian loss is ℓ_G = ½δ + ½ log|Σ|. (The code divides by H and drops additive constants.)'));

c.push(H1('3. Proofs'));
c.push(H2('Proposition 1 (the loss is the Student-t negative log-likelihood)'));
c.push(P('**Claim.** If r | τ ~ N(0, Σ/τ) with τ ~ Gamma(shape ν/2, rate ν/2), then r has density p(r) = Γ((ν+H)/2) / [Γ(ν/2)(νπ)^{H/2}|Σ|^{1/2}] · (1 + δ/ν)^{−(ν+H)/2}, so −log p = ℓ_T + (H/2) log π, and |Σ|^{1/2} = ∏ᵢ Lᵢᵢ.'));
c.push(PF('**Proof.** p(r) = ∫₀^∞ (τ/2π)^{H/2}|Σ|^{−1/2} e^{−τδ/2} · (ν/2)^{ν/2}/Γ(ν/2) · τ^{ν/2−1} e^{−ντ/2} dτ. Collecting powers of τ gives ∫ τ^{(ν+H)/2−1} e^{−τ(ν+δ)/2} dτ = Γ((ν+H)/2)(2/(ν+δ))^{(ν+H)/2}. The constants combine as (2π)^{−H/2}(ν/2)^{ν/2}2^{(ν+H)/2} = π^{−H/2} ν^{ν/2}, and ν^{ν/2}(ν+δ)^{−(ν+H)/2} = ν^{−H/2}(1+δ/ν)^{−(ν+H)/2}. Taking −log gives the formula. Since Σ = LLᵀ with L triangular, |Σ| = ∏Lᵢᵢ², so ½ log|Σ| = Σ log Lᵢᵢ. ∎'));
c.push(P('**By-product.** The posterior mean of the mixing variable is E[τ | r] = (ν+H)/(ν+δ). This weight reappears in Propositions 3 and 4. **Numerical check:** our code’s NLL plus (H/2) log π equals scipy’s multivariate_t NLL to 2·10⁻¹⁵.', { indent: { left: 360 } }));

c.push(H2('Proposition 2 (Gaussian limit: WG-Loss is the ν → ∞ case of WST-Loss)'));
c.push(P('**Claim.** As ν → ∞, ℓ_T(r; Σ, ν) − [½δ + ½ log|Σ|] → (H/2) log 2 for every fixed r, Σ. (The constant becomes (H/2) log 2π once the dropped (H/2) log π is restored.)'));
c.push(PF('**Proof.** (i) log(1+x) = x + O(x²), so ((ν+H)/2) log(1+δ/ν) = δ/2 + O(1/ν). (ii) By Stirling, log Γ(a+h) − log Γ(a) = h log a + O(1/a); with a = ν/2, h = H/2: log Γ(ν/2) − log Γ((ν+H)/2) = −(H/2) log(ν/2) + O(1/ν). Adding (H/2) log ν leaves (H/2) log 2. ∎'));
c.push(P('**Numerical check:** for ν = 10², 10⁴, 10⁶ the difference is 2.0883, 2.07953, 2.079442 versus (H/2) log 2 = 2.079442 (H = 6). **Meaning:** the learned ν lets the model choose between robust (small ν) and Gaussian (large ν) behaviour; ν has to be kept above 2 for the covariance ν/(ν−2)·Σ to exist (the code uses ν = 2.05 + softplus(η)).', { indent: { left: 360 } }));

c.push(H2('Proposition 3 (bounded influence, with the exact constant)'));
c.push(P('**Claim.** For ρ_T(z) = ((ν+H)/2) log(1+‖z‖²/ν): ∇_z ρ_T = w(z)·z with w(z) = (ν+H)/(ν+‖z‖²), and sup_z ‖∇_z ρ_T‖ = (ν+H)/(2√ν), attained at ‖z‖ = √ν. The Gaussian gradient ∇_z(½‖z‖²) = z is unbounded. In residual coordinates, ‖∇_r ℓ_T‖ ≤ (ν+H)/(2√ν · σ_min(L)).'));
c.push(PF('**Proof.** ∇_z ρ_T = ((ν+H)/2) · (2z/ν)/(1+‖z‖²/ν) = (ν+H)z/(ν+‖z‖²). Its norm is (ν+H) f(s) with s = ‖z‖ and f(s) = s/(ν+s²). f′(s) = (ν − s²)/(ν+s²)², which is positive for s < √ν and negative after, so f is maximal at s = √ν with f = 1/(2√ν). In residual coordinates z = L⁻¹r, so ∇_r = L⁻ᵀ∇_z and ‖L⁻ᵀ‖₂ = 1/σ_min(L). ∎'));
c.push(P('**Caveat (important).** The bound is uniform in whitened coordinates. In raw residual coordinates it scales with 1/σ_min(L), which is finite for any fixed positive-definite L but is not bounded uniformly during training, because our parameterisation only enforces Lᵢᵢ ≥ 10⁻³. This is one reason the regularised variants (diagonal floor 0.05) were tried. **Numerical check:** the grid maximum 2.45420 at s = 2.302 matches (ν+H)/(2√ν) = 2.45420 at √ν = 2.302 (ν = 5.3, H = 6); finite-difference gradient error 3·10⁻¹⁰.', { indent: { left: 360 } }));

c.push(H2('Proposition 4 (stationarity and Fisher consistency of the learned Σ)'));
c.push(P('**Claim.** (a) For fixed ν, a stationary point of E[ℓ_T] in Σ satisfies Σ = E[(ν+H) rrᵀ/(ν+rᵀΣ⁻¹r)]. (b) If r ~ t_ν(0, Σ₀) then Σ = Σ₀ satisfies this equation, so the population minimiser is Σ₀ (Fisher consistency of the scale matrix).'));
c.push(PF('**Proof.** (a) With δ = rᵀΣ⁻¹r: ∂δ/∂Σ = −Σ⁻¹rrᵀΣ⁻¹ and ∂ log|Σ|/∂Σ = Σ⁻¹. Hence ∂ℓ_T/∂Σ = ½Σ⁻¹ − ((ν+H)/2) Σ⁻¹rrᵀΣ⁻¹/(ν+δ). Setting the expectation to zero and multiplying by 2Σ on both sides gives Σ = E[(ν+H)rrᵀ/(ν+δ)]. (b) Write r = Σ₀^{1/2}z with z spherical. By symmetry E[(ν+H)zzᵀ/(ν+‖z‖²)] = c·I with c = E[(ν+H)‖z‖²/(ν+‖z‖²)]/H. For a spherical t, u = ‖z‖²/(ν+‖z‖²) ~ Beta(H/2, ν/2), so E[u] = H/(H+ν) and c = (ν+H)·H/((H+ν)H) = 1. Thus the right-hand side equals Σ₀. ∎'));
c.push(P('**Numerical check (4·10⁶ samples, H = 4, ν = 6):** relative error of the fixed-point equation 9·10⁻⁴; E[u] = 0.39995 versus H/(H+ν) = 0.4. **Note:** the sample covariance of t-data converges to ν/(ν−2)·Σ₀ (checked), which is why Σ here is called a scale matrix, not the covariance.', { indent: { left: 360 } }));

c.push(H2('Proposition 5 (descent guarantee: the Student-t loss is a majorise–minimise reweighted least-squares problem)'));
c.push(P('**Claim.** The Student-t loss is not convex in r, but for any δ₀ ≥ 0, ((ν+H)/2) log(ν+δ) ≤ ((ν+H)/2)[log(ν+δ₀) + (δ−δ₀)/(ν+δ₀)] with equality at δ = δ₀. The right side is a weighted Mahalanobis quadratic with weight w₀ = (ν+H)/(ν+δ₀).'));
c.push(PF('**Proof.** log is concave, so it lies below its tangent at ν+δ₀. Multiplying by (ν+H)/2 > 0 preserves the inequality. Minimising the surrogate decreases the true loss monotonically (standard MM argument), and its gradient at δ₀ equals that of the loss. ∎'));
c.push(P('**Meaning:** each outlier is automatically down-weighted by w, which explains the observed robustness, and the reweighting is exactly the EM weight of Proposition 1. **Numerical check:** maximum violation of the inequality over 10⁵ random pairs is −4.6·10⁻¹¹ (never positive). **Honest limit:** this describes one reweighted step; it does not prove that Adam on the joint problem (network, L, ν) converges to a global minimum — we do not claim that.', { indent: { left: 360 } }));

c.push(H2('Proposition 6 (why the log-determinant is needed; Gaussian MLE of Σ)'));
c.push(P('**Claim.** Let S = E[rrᵀ] ≻ 0 and Ω = Σ⁻¹. The function J(Ω) = tr(ΩS) − log|Ω| is strictly convex with unique minimiser Ω = S⁻¹, i.e. Σ = S. Without the log|Ω| term, tr(ΩS) is minimised only in the limit Ω → 0.'));
c.push(PF('**Proof.** tr(ΩS) is linear in Ω and −log|Ω| is strictly convex on the positive-definite cone. The gradient is S − Ω⁻¹ = 0 at Ω = S⁻¹. Without the log term, tr(ΩS) ≥ 0 for Ω ⪰ 0 and its infimum 0 is approached as Ω → 0 and never attained. ∎'));
c.push(P('**Consequence:** a purely quadratic learned-weight loss such as MSE with a learnable Σ⁻¹ degenerates (all weights shrink to zero) if both the network and the weights minimise the same objective. QDF avoids this by a bilevel scheme on separate data splits; the likelihood form avoids it with the log-determinant. This is a genuine structural difference between WG-Loss and QDF.', { indent: { left: 360 } }));

c.push(H2('Proposition 7 (spectral form: diagonalisation of a circulant Σ)'));
c.push(P('**Claim.** Let Σ be symmetric circulant, Σ = F*diag(λ)F, with F the orthonormal DFT and λ_k = λ_{H−k} > 0. For R = F r, rᵀΣ⁻¹r = Σ_{k=0}^{H−1}|R_k|²/λ_k = Σ_{k=0}^{H/2} w_k|R_k|²/λ_k, and log|Σ| = Σ_{k=0}^{H−1} log λ_k = Σ_{k=0}^{H/2} w_k log λ_k, with w₀ = w_{H/2} = 1 and w_k = 2 otherwise (H even). The model has H/2+1 = 49 free parameters per channel (versus H(H+1)/2 = 4,656 for a full Σ).'));
c.push(PF('**Proof.** Circulant matrices are diagonalised by the DFT, so Σ⁻¹ = F*diag(1/λ)F and rᵀΣ⁻¹r = (Fr)*diag(1/λ)(Fr). For real r, R_{H−k} = conj(R_k) and λ_{H−k} = λ_k, so the terms k and H−k are equal for 0 < k < H/2; folding them gives weight 2, while k = 0 and k = H/2 are self-conjugate. The determinant is the product of the eigenvalues, with the same folding. The count follows from λ₀,…,λ_{H/2} being free. ∎'));
c.push(P('**Numerical check (H = 96):** direct solve gives 193.6450640 and the spectral sum 193.6450640; log-determinants −16.6644237 versus −16.6644237. **Relation to the Whittle likelihood:** the expression Σ_k(|R_k|²/λ_k + log λ_k) is the Whittle form; Subba Rao & Yang show that for stationary processes with a spectrum bounded away from zero the difference to the exact Gaussian likelihood is of order 1/n. We did not verify those conditions for 96-step forecast residuals, so the circulant model must be regarded as an approximation (it assumes wrap-around correlation). **Relation to FreDF:** FreDF is an unweighted ℓ1 Fourier loss; our spectral loss is a learned, per-frequency-weighted version, not a special case of it.', { indent: { left: 360 } }));

c.push(H2('Proposition 8 (when does a learned Gaussian Σ change a linear model? — and a correction)'));
c.push(P('**Claim.** Let Y = XB + E where the N rows of E are i.i.d. N(0, Σ) (identical regressors X for all H outputs, one shared Σ). Then the GLS (= Gaussian maximum-likelihood) estimator of B equals OLS, and the profile-likelihood Σ is the residual covariance. If instead several channels with different Σ_c share the same weights B, GLS ≠ OLS in general.'));
c.push(PF('**Proof.** With vec(Y) = (I_H ⊗ X)vec(B) + vec(E) and Cov(vec E) = Σ ⊗ I_N: B̂_GLS = [(I⊗X)ᵀ(Σ⁻¹⊗I)(I⊗X)]⁻¹(I⊗X)ᵀ(Σ⁻¹⊗I)vec(Y) = [Σ⁻¹⊗XᵀX]⁻¹(Σ⁻¹⊗Xᵀ)vec(Y) = (Σ⊗(XᵀX)⁻¹)(Σ⁻¹⊗Xᵀ)vec(Y) = (I⊗(XᵀX)⁻¹Xᵀ)vec(Y) = vec(B̂_OLS). With channel-specific Σ_c and a shared B, the normal equations are Σ_c Σ_c⁻¹⊗X_cᵀX_c vec(B) = Σ_c (Σ_c⁻¹⊗X_cᵀ)vec(Y_c); the Kronecker factors no longer cancel. ∎'));
c.push(P('**Correction to the earlier report text.** Our DLinear shares its weights across the seven channels while Σ_c is learned per channel. Therefore the equivalence “Gaussian GLS ≡ OLS” does **not** apply to our DLinear experiments, and a learned Gaussian Σ_c can legitimately change the solution by re-weighting channels and horizon steps (numerical check: shared B with two different Σ_c gives a GLS–OLS gap of 0.378, versus 4·10⁻¹⁶ with a shared Σ). The equivalence is correct only as a statement about one channel, or about identical Σ across channels. The empirical finding that WG-Loss behaves like WST on ETTh1 should therefore not be explained by this proposition. Also, even where it applies, it concerns the global optimum; SGD paths and early stopping still differ.', { indent: { left: 360 } }));

c.push(H1('4. Summary of what is and is not established'));
c.push(table([2500, 1700, CW - 4200], ['Statement', 'Status', 'Basis'], [
  ['Loss = Student-t NLL; Gaussian is the ν→∞ limit', { t: 'Proved', bold: true }, 'Props. 1–2; checked against scipy'],
  ['Bounded gradient in whitened space, constant (ν+H)/(2√ν)', { t: 'Proved', bold: true }, 'Prop. 3; raw-residual bound depends on σ_min(L)'],
  ['Σ is Fisher-consistent; fixed-point equation', { t: 'Proved', bold: true }, 'Prop. 4; simulation agrees'],
  ['Reweighted-least-squares / MM descent step', { t: 'Proved', bold: true }, 'Prop. 5; no global convergence claim for Adam'],
  ['Log-determinant prevents collapse; differs from QDF’s quadratic loss', { t: 'Proved', bold: true }, 'Prop. 6'],
  ['Spectral form: exact diagonalisation for circulant Σ', { t: 'Proved', bold: true }, 'Prop. 7; accuracy as a model of real residuals is an approximation'],
  ['Spectral Σ improves forecasts', { t: 'Empirical only', bold: true }, 'ETTh2 gain ≈ −2.5 %, ETTh1 DLinear ≈ +1 %; 3 seeds'],
  ['Learned Σ decorrelates residuals', { t: 'Not supported', bold: true }, 'No measurable decorrelation in our diagnostics'],
  ['Generalisation bound / convergence of the full training', { t: 'Not proved', bold: true }, 'Open; would be needed for a stronger theory contribution'],
], { size: 16 }));
c.push(new Paragraph({ spacing: { after: 100 }, children: [] }));
c.push(P('**Suggestion for the paper’s theory section:** state Propositions 1–7 as lemmas with these proofs, present the correction in Proposition 8 explicitly, and position the main contribution as “Student-t, spectral variant of likelihood-based learned-covariance losses, with analysis and an honest empirical study”. A generalisation bound (for example via Rademacher complexity of the covariance class, spectral 49 parameters versus full 4,656) would be the natural next theorem, but it is not proved here.'));

const doc = new Document({ numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  styles: { default: { document: { run: { font: FONT, size: 22 } } } },
  sections: [{ properties: { page: { size: { width: A4W, height: A4H }, margin: { top: MARG, bottom: MARG, left: MARG, right: MARG } } }, footers: { default: footer }, children: c }] });
Packer.toBuffer(doc).then(b => { fs.writeFileSync('/mnt/user-data/outputs/Formula_Novelty_and_Proofs.docx', b); console.log('written'); });
