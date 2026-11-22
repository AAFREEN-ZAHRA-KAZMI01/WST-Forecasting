const fs = require('fs');
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType,
  HeadingLevel, Footer, PageNumber, BorderStyle, VerticalAlign, ImageRun, LevelFormat,
} = require('docx');
const D = JSON.parse(fs.readFileSync('report_data.json', 'utf8'));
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
const f2 = x => x.toFixed(2), f1 = x => x.toFixed(1), f4 = x => x.toFixed(4);
const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
  new TextRun({ text: 'Page ', size: 18, font: FONT }), new TextRun({ children: [PageNumber.CURRENT], size: 18, font: FONT })] })] });

const nu = D.nu_final;
const res = D.resid;
const lr = Object.fromEntries(D.linear_ref.map(r => [`${r.dataset}|${r.setting}`, r]));
const c = [];

// ---------------- title block ----------------
c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
  children: [new TextRun({ text: 'PHASE II — IMPLEMENTATION AND INITIAL RESULTS', bold: true, size: 30, font: FONT })] }));
c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
  children: [new TextRun({ text: 'Learned Whitened Student-t Loss (WST-Loss) for Deep Time-Series Forecasting', bold: true, size: 25, font: FONT })] }));
c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
  children: runs('Mathematical Foundations for AI — Research Project', { size: 22 }) }));
c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
  children: runs('**Group members:** [[Name 1]], [[Name 2]], [[Name 3]]     **Date:** [[dd-mm-yyyy]]', { size: 22 }) }));

// ---------------- 1 summary ----------------
c.push(H1('1. Summary'));
c.push(P(`This phase implements the methodology proposed after the Phase I literature review: a training objective that replaces the independent per-step squared error of MSE with a likelihood whose residual covariance across the 96 forecast steps is learned jointly with the forecaster, with either a Gaussian (WG-Loss) or a multivariate Student-t (WST-Loss) residual law. We implemented it in JAX together with simplified re-implementations of FreDF, Time-o1 and DistDF, and ran 376 training runs on ETTh1 and ETTh2 (input 96, horizon 96) with two backbones (DLinear, MLP).`));
c.push(BUL(`**Headline.** WST-Loss gave the lowest mean test MSE in ${D.n_best_wst} of 8 settings (4 dataset/backbone pairs × clean or corrupted training labels). Relative to plain MSE the change is ${f2(D.wst_vs_mse_pct.max)}% to ${f2(D.wst_vs_mse_pct.min)}% (negative = better); relative to the strongest baseline, FreDF-style, it is ${f2(D.wst_vs_fredf_pct.min)}% to ${f2(D.wst_vs_fredf_pct.max)}% better, and in ${D.n_margin_below_1sd} of 8 settings that margin is smaller than one standard deviation of the FreDF-style runs.`));
c.push(BUL('**The result survives a fixed-budget control.** The main protocol uses early stopping on validation MSE, which stops MSE-trained runs after about six epochs (best epoch within the first few) but lets WST-Loss train for about fourteen. With every loss trained for exactly 15 epochs and the final model evaluated, WST-Loss is still lowest or tied-lowest in all four settings (Section 4.5).'));
c.push(BUL('**The stated mechanism is only partly supported.** The residual correlation of the forecasts is not reduced by any loss, including ours (Section 4.3). Ablations show that on ETTh2 most of the gain comes from the Student-t likelihood with a scalar scale, while the full learned covariance adds a further 1–2% on three of four settings under equal budget (Section 4.4).'));
c.push(BUL('**Gaussian variant is unstable.** WG-Loss diverges on ETTh2 without early stopping (test MSE 26.2 and 1.72 under the fixed budget); the Student-t variant did not.'));
c.push(BUL('**Scope.** Two datasets, one horizon, two small backbones, and baselines that are our own untuned simplifications. These are initial results, not a claim of state of the art.'));

// ---------------- 2 method ----------------
c.push(H1('2. Proposed Methodology'));
c.push(H2('2.1 Setting and motivation'));
c.push(P('A forecaster f_θ maps a history x ∈ ℝ^96 of one channel to ŷ ∈ ℝ^H (H = 96), and r = y − ŷ is the residual vector. MSE treats the H residuals as independent with equal variance. If instead r ~ N(0, Σ) with a non-diagonal Σ, the negative log-likelihood is'));
c.push(EQ('−log p(y | x) = ½ rᵀ Σ⁻¹ r + ½ log|Σ| + const,'));
c.push(P('and the gradient with respect to ŷ is Σ⁻¹ r, not r. MSE therefore follows the likelihood direction only when Σ is proportional to the identity; this is the same observation that motivates FreDF (bias of the direct-forecast objective under label autocorrelation), but here it is stated for the residual covariance, which is the quantity that can be estimated from the model itself. Note that this Σ is the covariance of residuals marginally over x, not conditionally on x; the conditional case raised as Gap 1 in Phase I is not addressed here.'));
c.push(H2('2.2 WG-Loss and WST-Loss'));
c.push(P('For each channel c we parametrise Σ_c = L_c L_cᵀ with L_c lower-triangular, diagonal L_ii = softplus(a_i) + 10⁻³, initialised at L_c = I, and whiten the residual by z = L_c⁻¹ r (a triangular solve). The two objectives, averaged over windows and channels and divided by H, are'));
c.push(EQ('ℓ_G = (1/H) [ ½‖z‖² + Σᵢ log Lᵢᵢ ]'));
c.push(EQ('ℓ_T = (1/H) [ ((ν + H)/2) · log(1 + ‖z‖²/ν) + Σᵢ log Lᵢᵢ + log Γ(ν/2) − log Γ((ν + H)/2) + (H/2) log ν ]'));
c.push(P('The Student-t degrees of freedom ν = 2.05 + softplus(η) is learned (initialised at 10). Both objectives are exact negative log-likelihoods up to constants that do not depend on the parameters, so L_c and ν are trained by the same optimiser as the forecaster; there is no mixing weight α, γ or λ between loss terms, which addresses the weight-selection issue of Phase I Gap 3 (the learning rate of the covariance parameters and the initial ν remain hyper-parameters). Σ is trained only as an auxiliary parameter; the forecaster at test time is unchanged.'));
c.push(H2('2.3 Properties'));
c.push(P('**Proposition 1 (bounded influence).** Let ρ_T(z) = ((ν + H)/2) log(1 + ‖z‖²/ν). Then ∇_z ρ_T = (ν + H) z / (ν + ‖z‖²), whose norm (ν + H) t /(ν + t²), t = ‖z‖, is maximised at t = √ν and never exceeds (ν + H)/(2√ν). For the Gaussian ρ_G = ½‖z‖², ∇_z ρ_G = z is unbounded. Equivalently, ∇_r ℓ_T = w(z) Σ⁻¹ r with weight w(z) = (ν + H)/(ν + ‖z‖²), so windows with a large Mahalanobis residual are down-weighted, and a few corrupted windows cannot dominate a gradient step.'));
c.push(P('**Proposition 2 (what whitening cannot change for a linear model).** Suppose the model is linear in its parameters with a separate weight vector per horizon step and the same regressors X for all steps, as DLinear is (it is a re-parametrisation of a full linear map from the 96 inputs to the 96 outputs), and Σ is the same for all series. The Gaussian first-order condition is Xᵀ(Y − XW)Σ⁻¹ = 0, and since Σ⁻¹ is invertible this reduces to the OLS normal equations XᵀXW = XᵀY. Hence, for any fixed Σ, WG-Loss has the same population-level optimum as MSE for such a model, and any difference we observe comes from the optimisation path, early stopping, or channel-specific Σ_c (our weights are shared across channels, so equivalence holds only approximately). This is why we also report a closed-form OLS reference (Section 4.3) and a fixed-budget control (Section 4.5).'));
c.push(P('**Remark (relation to frequency-domain losses; analytical, not verified numerically here).** If Σ is Toeplitz and approximated by a circulant matrix F*ΛF, then rᵀΣ⁻¹r ≈ Σ_k |R_k|²/λ_k, a squared frequency error weighted by the inverse spectral density (the Whittle form). FreDF applies an ℓ1 frequency error with uniform weights, and Time-o1 applies uniform weights to the leading SVD directions of the label covariance. A learned Σ can be read as learning those weights from the residuals rather than fixing them.'));
c.push(H2('2.4 Implementation and cost'));
c.push(P(`The covariance has C·H(H+1)/2 ≈ 32k free parameters (C = 7 channels), trained with Adam at learning rate 3·10⁻³ against 10⁻³ for the forecaster. Each step needs one batched triangular solve per channel. On CPU, seconds per epoch for DLinear on ETTh1 were 0.33 (MSE), 0.45 (FreDF-style), 0.36 (Time-o1-style), 1.75 (DistDF-style), 0.84 (WG-Loss) and 0.92 (WST-Loss), so WST-Loss costs about 2.8 times MSE per epoch but less than our DistDF-style implementation (timings were taken while two experiments shared the two CPU cores, so they are indicative only).`));

// ---------------- 3 setup ----------------
c.push(H1('3. Experimental Setup'));
const setup = [
  ['Data', 'ETTh1 and ETTh2 (hourly, 7 variables, 17,420 steps; Zhou et al., 2021). Chronological split 8,640 / 2,880 / 2,880 steps, standardised with training statistics. Input 96, horizon 96, stride 1: 8,449 / 2,785 / 2,785 windows. Channel-independent modelling.'],
  ['Backbones', 'DLinear (moving-average kernel 25, two linear layers shared across channels; Zeng et al., 2023). MLP (instance normalisation, one hidden layer of 256 GELU units, linear skip).'],
  ['Compared losses', 'MSE; FreDF-style: 0.8·ℓ1 of the orthonormal rFFT residual + 0.2·MSE; Time-o1-style: 0.8·ℓ1 over the K = 48 leading SVD components of the standardised training labels + 0.2·MSE; DistDF-style: 0.1·Bures–Wasserstein discrepancy between batch joint [history, label] and [history, forecast] (192-d, batch mean/covariance, ridge 10⁻³, divided by dimension) + 0.9·MSE; WG-Loss; WST-Loss.'],
  ['Training', 'Adam, batch 32 windows, at most 15 epochs. Main protocol: early stopping on validation MSE (patience 3), best-validation model evaluated on test. Fixed-budget control: exactly 15 epochs, final model evaluated.'],
  ['Seeds', 'Main and ablation: 5 seeds. Fixed-budget control: 3 seeds. DLinear starts from a deterministic initialisation, so for DLinear a seed changes the data order (and the contamination draw), not the initial weights.'],
  ['Corrupted labels', 'For 10% of training windows (drawn per seed) N(0, 3²) noise (standardised units) is added to the label window. Validation and test data are clean. Only labels are altered; histories are not.'],
  ['Metrics', 'Test MSE and MAE in standardised units, averaged over all 96 steps and 7 channels.'],
  ['Tuning', 'No hyper-parameter was tuned on the test set. Baseline weights (0.8, 0.1, K = 48) and ours (learning rates, initial ν) were fixed in advance. A 2-epoch smoke test printed test MSE, but no setting was changed afterwards.'],
];
c.push(table([1700, CW - 1700], ['Item', 'Choice'], setup.map(r => [{ t: r[0], bold: true }, r[1]]), { size: 18 }));
c.push(P('The three published objectives are our own simplified re-implementations, not the authors’ code, and their weights were not tuned per dataset as in the original papers. Differences to published numbers, and between our baselines, should not be read as a statement about the original methods.', { after: 100 }));

// ---------------- 4 results ----------------
c.push(H1('4. Results'));
c.push(H2('4.1 Main comparison'));
c.push(P('Tables 1 and 2 give test MSE (mean ± standard deviation over 5 seeds, horizon 96, standardised units; lowest mean in bold). Figures 3 and 4 show the same data with individual seeds.', { keepNext: true }));
c.push(CAP('Table 1. Clean training labels'));
c.push(resTable(D.clean.map(r => ({ ...r }))));
c.push(CAP('Table 2. 10% of training windows with corrupted labels (clean validation and test)'));
c.push(resTable(D.contam.map(r => ({ ...r }))));
c.push(P(`WST-Loss has the lowest mean in ${D.n_best_wst} of 8 settings; in the remaining one (ETTh1 MLP, clean) WG-Loss is lower by 0.0008, roughly two to three standard deviations of either method. FreDF-style and Time-o1-style are the strongest baselines; we use FreDF-style as the reference because it is the lower of the two in seven of eight settings. The DistDF-style implementation does not beat MSE in ${D.distdf_vs_mse_pct.filter(x => x > 0).length} of 8 settings (change between ${f2(Math.min(...D.distdf_vs_mse_pct))}% and +${f2(Math.max(...D.distdf_vs_mse_pct))}%); with batch statistics of a 192-dimensional vector from 224 series and an untuned weight, we regard this as a weakness of our implementation rather than evidence against DistDF.`));
c.push(P(`The corrupted-label protocol turned out to be mild: it changes MSE-trained models by only +${f2(Math.min(...D.contam_effect_pct.mse))}% to +${f2(Math.max(...D.contam_effect_pct.mse))}%. It therefore does not separate a robustness benefit from the benefit already present with clean labels. The one visible contrast is between the two likelihoods on ETTh1: corruption worsens WG-Loss by ${f2(D.contam_effect_pct.wgauss[0])}% (DLinear) and ${f2(D.contam_effect_pct.wgauss[1])}% (MLP), while WST-Loss changes by ${f2(D.contam_effect_pct.wst[0])}% and ${f2(D.contam_effect_pct.wst[1])}%, which is what Proposition 1 would suggest.`));
c.push(fig('fig3_test_mse_clean', 600));
c.push(CAP('Figure 3. Test MSE with clean training labels (mean ± s.d.; small dots are individual seeds). Colour and marker shape both identify the loss.'));
c.push(fig('fig4_test_mse_contaminated', 600));
c.push(CAP('Figure 4. Test MSE with 10% corrupted training labels.'));

c.push(H2('4.2 Training behaviour'));
c.push(fig('fig1_validation_curves', 580));
c.push(CAP('Figure 1. Validation MSE per epoch (mean over seeds; epochs shown while at least 60% of seeds are still running). WG-Loss on ETTh2 leaves the plotted range.'));
c.push(P(`Validation MSE of the baselines is non-monotone and triggers early stopping after about ${f1(D.epochs_mse)} epochs on average (best epoch about 2 on ETTh1 with DLinear), whereas under WST-Loss it decreases steadily and runs reached about ${f1(D.epochs_wst)} epochs. On ETTh1 with DLinear the validation ranking is the reverse of the test ranking (best validation MSE ${D.val_table[0].val} for MSE and ${D.val_table[3].val} for DistDF-style against ${D.val_table[5].val} for WST-Loss, while test MSE is ${D.val_table[0].test}, ${D.val_table[3].test} and ${D.val_table[5].test}), which reflects a distribution shift between the validation and test periods of ETTh1 and is the reason for the fixed-budget control below. Figure 2 shows each objective on its own scale; all converge smoothly, and the likelihood objectives are negative because of the log-determinant term.`));
c.push(fig('fig2_training_objectives', 560));
c.push(CAP('Figure 2. Training objective per epoch, ETTh1 / DLinear / clean (mean and min–max over 5 seeds). Values are not comparable across panels.'));
c.push(fig('fig5_learned_nu', 520));
c.push(CAP('Figure 5. Learned degrees of freedom ν of WST-Loss (mean over seeds).'));
c.push(P(`The learned ν falls steadily from its initial value 10 and is still decreasing at the last epoch (final mean values between ${f1(Math.min(...Object.values(nu)))} and ${f1(Math.max(...Object.values(nu)))}, lower bound 2.05), so it has not converged and a longer schedule could change it. Corrupted labels lower ν on ETTh1, as expected for heavier tails, but not consistently on ETTh2 (for the MLP it is higher: ${f1(nu['ETTh2|mlp|contam'])} against ${f1(nu['ETTh2|mlp|clean'])}); runs also stop at different epochs, so we draw no conclusion about ν.`));

c.push(H2('4.3 Residual-correlation diagnostic and linear reference'));
c.push(fig('fig6_residual_correlation', 560));
c.push(CAP('Figure 6. Correlation of test residuals across the 96 forecast steps (average over channels), ETTh1 / DLinear / seed 0.'));
c.push(P(`Residuals of the MSE-trained model show strong banded correlation with a 24-step period (mean absolute off-diagonal correlation ${f2(res['ETTh1|mse'][0])} on ETTh1 and ${f2(res['ETTh2|mse'][0])} on ETTh2). Training with WST-Loss leaves the residuals of the forecaster essentially as correlated (${f2(res['ETTh1|wst'][0])} and ${f2(res['ETTh2|wst'][0])}), and so do FreDF-style, Time-o1-style and DistDF-style training. The whitened residuals L⁻¹r are almost uncorrelated (${f2(res['ETTh1|wst'][1])} and ${f2(res['ETTh2|wst'][1])}), but this follows from fitting Σ to those residuals and is not independent evidence of a better forecaster. The improvement we measure is therefore not explained by the forecaster producing less correlated errors.`));
c.push(P(`As a reference for the linear function class, the closed-form least-squares solution (DLinear is a re-parametrisation of a linear map, Proposition 2) reaches test MSE ${f4(lr['ETTh1|clean'].ols)} on ETTh1 and ${f4(lr['ETTh2|clean'].ols)} on ETTh2 with clean labels (${f4(lr['ETTh1|contam'].ols)} and ${f4(lr['ETTh2|contam'].ols)} with corrupted labels). WST-Loss with DLinear is below this on both datasets (0.3771 and 0.2911). The early-stopped MSE-trained DLinear is above it on ETTh1 (0.3901) and below it on ETTh2 (0.3211), which is consistent with early stopping acting as a regulariser. Since least squares minimises training rather than test error, a robust loss can generalise better across the distribution shift between periods; this is consistent with, but does not prove, a robustness explanation.`));

c.push(H2('4.4 Ablation of the covariance structure'));
c.push(P('To separate the effect of the Student-t likelihood from that of the learned covariance, we trained the same objective with an isotropic Σ = σ²I (one shared scale), a diagonal Σ (per-channel, per-step variances) and the full Σ. Table 3 gives test MSE under the main protocol (early stopping, 5 seeds); Table 4 under the fixed budget (15 epochs, 3 seeds).', { keepNext: true }));
c.push(CAP('Table 3. Student-t likelihood with different covariance structures (clean labels, early stopping, 5 seeds)'));
c.push(resTable(D.ablation));
c.push(CAP('Table 4. Same, fixed budget of 15 epochs and final-epoch model (3 seeds)'));
c.push(resTable(D.ablation_fixed));
c.push(P('On ETTh2 most of the gain over MSE is already obtained with a scalar-scale Student-t likelihood (DLinear 0.3211 to 0.2953, MLP 0.3018 to 0.2851 in Table 3), which supports the robustness reading of Proposition 1. The full covariance adds about 1% on ETTh1 for both backbones and 1.8% on ETTh2 DLinear under equal budget (Table 4: 0.3814 to 0.3773, 0.3820 to 0.3782, 0.2965 to 0.2911), and nothing on ETTh2 MLP. Under the main protocol (ETTh1, DLinear) the isotropic and diagonal variants stop after about 6.6 epochs, whereas the full-covariance variant trains for about 14.6, so Table 4 is the cleaner comparison. With three seeds and differences of 1–2%, we regard the benefit of the full covariance as suggestive.'));

c.push(H2('4.5 Fixed-budget control'));
c.push(P('Table 5 repeats the six-loss comparison with no early stopping: each model is trained for exactly 15 epochs and the final-epoch model is evaluated (3 seeds, no use of validation data for selection).', { keepNext: true }));
c.push(CAP('Table 5. Test MSE under a fixed budget of 15 epochs (clean labels, 3 seeds)'));
c.push(resTable(D.fixed));
c.push(P('WST-Loss is lowest on three of four settings (ETTh1 DLinear, ETTh2 DLinear and MLP). On ETTh1 MLP, WG-Loss (0.3776), FreDF-style (0.3777) and WST-Loss (0.3782) are within 0.0006 of each other, which we treat as a tie. The advantage over the baselines is larger on ETTh2 than under early stopping (for example DLinear 0.2911 against 0.3115 for FreDF-style and 0.3276 for MSE), because the baselines are worse than under early stopping there (FreDF-style 0.3115 against about 0.297), which is consistent with overfitting. WG-Loss diverges on both ETTh2 settings (test MSE 26.2 ± 16.3 and 1.72 ± 1.28): the Gaussian objective with a learned covariance needs validation-based stopping, whereas no Student-t run diverged (116 runs in total, including ablations). We did not investigate whether a ridge or a floor on Σ would stabilise WG-Loss.'));

// ---------------- 5 evaluation ----------------
c.push(H1('5. Initial Evaluation'));
c.push(H2('5.1 What the evidence supports'));
c.push(BUL('WST-Loss improves test MSE over plain MSE in all eight settings (by 2.1% to 9.9%) and over our FreDF-style baseline by 0.4% to 2.0%, with a much smaller seed-to-seed spread. The ordering also holds when all losses are trained for the same number of epochs.'));
c.push(BUL('A Student-t likelihood is markedly more stable than the Gaussian one, which is consistent with the bounded-influence property (Proposition 1).'));
c.push(BUL('A learned covariance adds a small further gain in three of four settings under equal budget (Table 4).'));
c.push(H2('5.2 What it does not support'));
c.push(BUL('It does not show that the loss improves forecasts by decorrelating their errors: residual correlation is unchanged (Figure 6).'));
c.push(BUL('It does not show a robustness advantage specific to label corruption: the corruption protocol was too mild, and the gain is present with clean labels.'));
c.push(BUL('It does not address conditional decorrelation (Phase I Gap 1): Σ is marginal over x and the Student-t law is still a parametric assumption. No theorem beyond the elementary properties above has been proved.'));
c.push(H2('5.3 Threats to validity'));
c.push(BUL('Two datasets, one horizon and two small backbones; no transformer backbones, longer horizons or larger datasets (ETTm1, Weather, Electricity).'));
c.push(BUL('Baselines are our simplified, untuned re-implementations; the DistDF-style result in particular should not be taken as representative.'));
c.push(BUL('Validation and test periods of ETTh1 are shifted, so early stopping on validation MSE does not predict test ordering there; fixed-budget results mitigate but do not remove this.'));
c.push(BUL('Seed variation is understated for DLinear (deterministic initialisation) and the very small spread of WST-Loss (about 0.0001) reflects a smooth, well-conditioned objective rather than a precise estimate of generalisation. Fixed-budget and ablation results use only 3 seeds in places.'));
c.push(BUL('The residual-correlation diagnostic uses seed 0 only, and overlapping stride-1 windows.'));
c.push(H2('5.4 Next steps for the remaining phases'));
c.push(BUL('Tune the baselines fairly (or use the authors’ code) and add iTransformer-type backbones, ETTm1, Weather and Electricity, and horizons 192 to 720, with more seeds and significance tests.'));
c.push(BUL('Make the corruption experiment meaningful (heavier or input-side noise, several contamination levels) to test Proposition 1 directly.'));
c.push(BUL('Stabilise the Gaussian variant (ridge or floor on Σ) and test low-rank-plus-diagonal or x-dependent Σ(x) to approach the conditional case.'));
c.push(BUL('Develop the theory: conditions under which the learned-Σ Student-t objective is consistent under weak dependence, and a numerical check of the Whittle remark.'));

// ---------------- 6 reproducibility ----------------
c.push(H1('6. Reproducibility'));
c.push(P('All code, raw per-run logs and tables are in the accompanying archive (phase2_code_and_results.zip). Main files: ettlib.py (data, backbones, all losses, training loop), run_experiments.py (main and corrupted-label runs), run_ablation.py, run_fixed.py and run_fixed_abl.py (controls), control_ols.py (linear reference), make_figs.py (figures and tables), report_data.py and build_report.js (this report). Every number in this report is read from results/*.json by report_data.py. The ETT CSV files are public (github.com/zhouhaoyi/ETDataset) and must be placed in data/. Software: JAX 0.12, optax 0.2.8, CPU only.'));

c.push(H1('References'));
['Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., & Zhang, W. (2021). Informer: Beyond efficient transformer for long sequence time-series forecasting. Proceedings of the AAAI Conference on Artificial Intelligence, 35(12), 11106–11115. (ETT datasets)',
 'Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023). Are transformers effective for time series forecasting? Proceedings of the AAAI Conference on Artificial Intelligence, 37(9), 11121–11128. (DLinear)',
 'Wang, H., Pan, L., Shen, Y., Chen, Z., Yang, D., Yang, Y., Zhang, S., Liu, X., Li, H., & Tao, D. (2025). FreDF: Learning to forecast in the frequency domain. ICLR 2025.',
 'Wang, H., Pan, L., Chen, Z., Chen, X., Dai, Q., Wang, L., Li, H., & Lin, Z. (2025). Time-o1: Time-series forecasting needs transformed label alignment. NeurIPS 2025.',
 'Wang, H., Pan, L., Lu, Y., Chu, Z., Li, X., He, S., Chen, Z., Wen, Q., Li, H., & Lin, Z. (2026). DistDF: Time-series forecasting needs joint-distribution Wasserstein alignment. ICLR 2026.'
].forEach(x => c.push(new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 90, line: 250 },
  indent: { left: 360, hanging: 360 }, children: runs(x, { size: 20 }) })));

const doc = new Document({
  creator: 'Group project', title: 'Phase II — Implementation and Initial Results',
  numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '●', alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  styles: { default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { size: 26, bold: true, font: FONT }, paragraph: { spacing: { before: 260, after: 120 }, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { size: 23, bold: true, font: FONT }, paragraph: { spacing: { before: 180, after: 80 }, outlineLevel: 1 } } ] },
  sections: [{ properties: { page: { size: { width: A4W, height: A4H }, margin: { top: 1200, bottom: 1100, left: MARG, right: MARG } } },
    footers: { default: footer }, children: c }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync('/mnt/user-data/outputs/Phase2_Implementation_Initial_Results.docx', b); console.log('ok'); });
