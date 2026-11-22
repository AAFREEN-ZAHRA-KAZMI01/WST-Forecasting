const fs = require('fs');
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType,
  HeadingLevel, Footer, PageNumber, BorderStyle, VerticalAlign, ImageRun, LevelFormat,
} = require('docx');
const D = JSON.parse(fs.readFileSync('imp_data.json', 'utf8'));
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
const c = [];
const T = (t, sz) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: t, bold: true, size: sz, font: FONT })] });
c.push(T('PHASE II — ADDENDUM', 30), T('Improving WST-Loss: Spectral Covariance, Smoothness Prior, Regularised Σ and LR Schedule', 25));
c.push(P('Course: Mathematical Foundations for AI — FAST-NUCES (MAI-1B). This addendum extends the Phase II report (WST-Loss versus MSE, FreDF-style, Time-o1-style and DistDF-style losses) with a controlled improvement study and the Colab notebooks that reproduce both the baseline and the updated code.', { align: AlignmentType.CENTER, after: 160 }));

c.push(H1('1. Motivation'));
c.push(P('The baseline WST-Loss learns a free lower-triangular Cholesky factor L per channel, i.e. H(H+1)/2 = 4,656 covariance parameters for H = 96, and trains for a variable number of epochs. We asked which targeted changes make the loss better, and tested each one separately so that credit is attributed correctly.'));

c.push(H1('2. Methods tested'));
c.push(H2('2.1 Spectral (circulant, Whittle-form) covariance — idea 1'));
c.push(P('If the forecast residual is approximately stationary, its covariance is nearly circulant and is diagonalised by the discrete Fourier transform. With R = rFFT(r) (orthonormal) and learned positive eigenvalues λ_k = softplus(θ_k) + 10⁻² for k = 0,…,48, the Gaussian quadratic form and log-determinant become diagonal sums:'));
c.push(EQ('‖z‖² = Σ_k w_k |R_k|² / λ_k ,      ½ log|Σ| = ½ Σ_k w_k log λ_k'));
c.push(P('with w_k = 2 except for the DC and Nyquist bins (w = 1). This is plugged into the same multivariate Student-t negative log-likelihood with learned ν as in WST-Loss. Parameters per channel drop from 4,656 to 49, and whitening becomes an element-wise division in frequency space.'));
c.push(H2('2.2 Regularisation of Σ — idea 4'));
c.push(BUL('**Smoothness prior (4a):** penalty 0.1 · mean((Δ² log λ_k)²), which prevents a jagged learned spectrum (variant 1+4a).'));
c.push(BUL('**Regularised Cholesky (4b):** L2 penalty μ = 10⁻³ on off-diagonal entries of L and a diagonal floor of 0.05, applied to both the Student-t (wst_reg) and Gaussian (wgauss_reg) models.'));
c.push(H2('2.3 Training schedule — idea 3'));
c.push(P('30 epochs with cosine learning-rate decay for both parameter groups (model 10⁻³, loss parameters 3·10⁻³), instead of 15 epochs at a constant rate (wst_sched; combined with ideas 1+4a as wst_all).'));

c.push(H1('3. Experimental protocol'));
c.push(P('Identical to the main study: ETTh1 and ETTh2, input 96 → horizon 96, split 8640/2880/2880, standardised on the training split, channel-independent; DLinear and MLP backbones; clean and 10 %-label-contaminated training (N(0, 3²) noise on 10 % of training windows; test always clean). Seeds 0–2 for every variant, 168 runs in total. Each run logs validation and test MSE after every epoch, so both the patience-3 early-stopping result and the last-epoch result are computed from the same run. The reference is the original WST re-run under the same logging (wst_base), so comparisons are paired by seed.'));

c.push(H1('4. Results'));
const names = ['WST (orig)', '1: spectral', '1+4a', '4b: reg. Σ', '3: schedule', '1+3+4a', 'WG-reg'];
const cols = [2300, ...Array(7).fill(0)].map((x, i) => i ? Math.floor((CW - 2300) / 7) : x); cols[0] += CW - cols.reduce((a, b) => a + b, 0);
for (const [rule, key] of [['early stopping (patience 3)', 'Table 1'], ['last epoch (no validation selection)', 'Table 2']]) {
  c.push(P(`**${key}.** Mean test MSE over 3 seeds, ${rule}. Bold = best in row.`, { keepNext: true, after: 60 }));
  c.push(table(cols, ['Setting', ...names], D.tables[rule], { size: 16 }));
  c.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
}
c.push(P('**Table 3.** Average percentage change of each variant relative to the original WST across the 8 settings (negative = better).', { keepNext: true, after: 60 }));
const sc = [3400, 1800, 1500, 1500, 1500]; sc[0] += CW - sc.reduce((a, b) => a + b, 0);
c.push(table(sc, ['Variant · rule', 'Mean Δ (%)', 'Better in', 'Worst (%)', 'Best (%)'],
  D.summary.filter(s => !s.variant.includes('Gaussian')).map(s => [`${s.variant} · ${s.rule.startsWith('early') ? 'ES' : 'last'}`, s.mean_pct_vs_wst.toFixed(2), `${s.settings_better}/${s.n}`, s.worst_pct.toFixed(2), s.best_pct.toFixed(2)]), { size: 17 }));
c.push(P('ES = early stopping. The regularised Gaussian variant is excluded from Table 3 because its last-epoch runs diverged on ETTh2 (test MSE up to 8.15), which makes an average meaningless; its rows are in Tables 1–2.', { size: 18, after: 140 }));
c.push(fig('fig7_improvements', 560));
c.push(CAP('Figure 1. Change in test MSE versus original WST. Each small dot is one setting; the large marker is the mean.'));
c.push(fig('fig8_improvement_curves', 520));
c.push(CAP('Figure 2. Per-epoch test MSE (clean setting, mean of 3 seeds).'));

c.push(H1('5. Discussion'));
c.push(BUL('**Spectral Σ is the only change with a clear effect.** On ETTh2 it lowers test MSE (e.g. MLP 0.2868 → 0.2796, about −2.5 %, consistent over three seeds) and also beats the FreDF-style and MSE baselines there. On ETTh1 DLinear it is about 1 % worse. A plausible reading is that the stationarity assumption matches ETTh2 residuals better than ETTh1 DLinear residuals; we did not test this directly.'));
c.push(BUL('**LR schedule:** −0.1 to −0.4 % in nearly every setting. This is within seed noise, so it indicates no harm rather than a gain.'));
c.push(BUL('**Regularised Cholesky:** no measurable effect (|Δ| < 0.3 %). The values μ, smoothness weight and floor were fixed a priori and not tuned, so this null result is conditional on them.'));
c.push(BUL('**Gaussian variant:** regularisation did not stabilise it. The Student-t term is what provides stability on ETTh2, consistent with the ablation in the main report.'));
c.push(BUL('**Combined (1+3+4a):** best average (−0.63 %), but this is almost entirely the contribution of idea 1.'));
c.push(H2('Limitations'));
c.push(P('Only three seeds were used; ETTh1 differences of ±0.5 % lie inside the noise, and only the ETTh2 spectral gain is solid. Two datasets and two backbones are a narrow base for general claims. All baselines are our own simplified re-implementations with untuned hyper-parameters. The reference WST was re-run for pairing, so its numbers differ from the main report by up to about 0.001. Novelty with respect to the literature on learned-covariance and Student-t losses has not been formally verified.'));

c.push(H1('6. Reproducibility: Colab notebooks and files'));
c.push(BUL('**A_Baseline_WST_Loss.ipynb** — baseline code: MSE, FreDF-style, Time-o1-style, DistDF-style, WG-Loss and WST-Loss. Default quick demo; FULL = True reproduces the 240-run grid.'));
c.push(BUL('**B_Updated_Spectral_WST_Loss.ipynb** — updated code with the spectral, regularised and scheduled variants; FULL = True reproduces the 168 runs of this addendum.'));
c.push(BUL('Both notebooks are self-contained (they download ETTh1/ETTh2, write the library file, run, plot training graphs) and embed our pre-computed tables and figures. They run on a CPU runtime.'));
c.push(BUL('Code and raw results: phase2_code_and_results.zip (ettlib.py, run_improved.py, analyze_imp.py, results_imp/, results_improvements.csv).'));

const doc = new Document({ numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  styles: { default: { document: { run: { font: FONT, size: 22 } } } },
  sections: [{ properties: { page: { size: { width: A4W, height: A4H }, margin: { top: MARG, bottom: MARG, left: MARG, right: MARG } } }, footers: { default: footer }, children: c }] });
Packer.toBuffer(doc).then(b => { fs.writeFileSync('/mnt/user-data/outputs/Phase2_Improvements_Addendum.docx', b); console.log('written'); });
