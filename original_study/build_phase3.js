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

const M3 = JSON.parse(fs.readFileSync('p3_mae.json','utf8'));
const nm = s => String(s).replace('ARST p=2','WST-AR(2)').replace('Spectral-WST','WST-S').replace('WST v1','WST').replace('FreDF-style','FreDF');
const c = [];
const ctr = (t,o={}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing:{after:o.after??50}, children: runs(t,{size:o.size||22,bold:o.bold}) });
c.push(ctr('Mathematical Foundations for AI — Research Project',{size:22}));
c.push(ctr('Phase 3: Implementation and Experimental Evaluation',{size:34,bold:true,after:80}));
c.push(ctr('Whitened Student-t Losses for Multi-Step Time-Series Forecasting',{size:26,after:80}));
c.push(ctr('Aafreen Zahra Kazmi (26I-7675), [Member 2], [Member 3]  |  FAST-NUCES, MAI-1B',{size:20}));
c.push(ctr('November 2026',{size:20,after:200}));

c.push(H1('1  Implementation of the Proposed Methodology'));
c.push(P('The methodology is a family of training losses that learn the covariance of the H-step forecast-error vector and use a multivariate Student-t likelihood instead of MSE (full derivation in the accompanying paper). The loss for residual r = y − ŷ, Σ = LLᵀ, z = L⁻¹r is:'));
c.push(eqn('e4', 1));
c.push(P('Three covariance models are implemented in JAX (ettlib.py): **WST** (full Cholesky, 4,656 parameters per channel), **WST-S** (circulant/spectral, 49) and **WST-AR(p)** (stationary AR(p) through partial autocorrelations, p + 1; main variant p = 2). Loss parameters are trained jointly with the forecaster and discarded at test time, so inference cost is identical to MSE training.'));
c.push(H2('1.1  Changes to the original methodology'));
c.push(P('The Phase 2 method was the full-covariance WST (and its Gaussian version WG). The following changes were made afterwards; each is a modification of the method, not a change of the evaluation protocol.'));
c.push(table([500, 3500, CW-4000], ['#','Change','Reason / evidence'], [
 ['1','Added spectral covariance (WST-S)','Full Σ has 4,656 parameters per channel; spectral Σ has 49 and gave the best result on ETTh2 (e.g. 0.2892 vs 0.2911, DLinear).'],
 ['2','Added AR(p) covariance via PACF (WST-AR)','Exact inverse-Cholesky whitening (Proposition 5); 3 parameters match 4,656 within noise (−0.31 %, p = 0.017 uncorrected).'],
 ['3','Gaussian WG kept only as an ablation','WG diverges on ETTh2 (test MSE 26.2 and 1.72 at the last epoch); the Student-t loss is the proposed one.'],
 ['4','Validation-based choice among the three models','Full WST and WST-AR lose to MSE on ETTm1 (+1.9 %, +1.6 %); selection by validation MSE beats MSE in 13/13 settings (post hoc, optimistic).'],
 ['5','Retracted an earlier claim','“GLS = OLS” does not hold for DLinear with shared weights and per-channel Σ; documented as a remark.'],
 ['6','Instructor feedback from the previous class','[To be filled by the group: list each feedback item and where it is addressed.]'],
],{size:17}));
c.push(CAP('Table 1. Change log relative to the Phase 2 methodology.'));

c.push(H1('2  Dataset, Preprocessing and Experimental Setup'));
c.push(table([2500, CW-2500],['Item','Setting'],[
 ['Datasets','ETTh1, ETTh2 (7 channels, hourly; main study); ETTm1 (15-min) in the extension'],
 ['Splits','Chronological 8,640 / 2,880 / 2,880 time steps (train / validation / test; ×4 for ETTm1)'],
 ['Preprocessing','Per-channel z-score using training statistics; sliding windows (stride 1); no other feature engineering (channel-independent forecasting)'],
 ['Task','Input 96 → horizon 96 (main); 192 and 336 (extension)'],
 ['Backbones','DLinear (moving-average kernel 25); MLP (96 → 256 GELU → H with linear skip)'],
 ['Optimisation','Adam; lr 1e-3 (network), 3e-3 (loss parameters); batch 32; ≤ 15 epochs; early stopping, patience 3 on validation MSE'],
 ['Robustness setting','10 % of training windows receive N(0, 3²) label noise; validation/test clean'],
 ['Seeds / metrics','5 seeds (main), 3 (extension); test MSE and MAE on standardised data'],
 ['Software','JAX 0.12, optax 0.2.8, CPU. Code: ettlib.py, run_*.py; Colab notebooks A (baseline) and B (updated)'],
],{size:17}));
c.push(CAP('Table 2. Experimental setup (reproducible with the supplied code and notebooks).'));

c.push(H1('3  Baseline Evaluation'));
c.push(P('Baselines: MSE (direct forecast), FreDF-style (time + Fourier ℓ₁, α = 0.8), Time-o1-style (α = 0.8, K = 48), DistDF-style (γ = 0.1). The last three are our own simplified re-implementations from the published descriptions and were not tuned. Table 3 gives MSE / MAE (mean of five seeds, clean training, H = 96).'));
c.push(table([1500,...Array(6).fill(1301)],['Setting','MSE','FreDF','Time-o1','DistDF','WG','WST (ours)'], M3.map(r=>r.map((x,i)=>i===0?x:x)),{size:15}));
c.push(CAP('Table 3. Test MSE / MAE. WG = Gaussian whitened loss (ablation). WST has the lowest MAE in three of four settings (WG is 0.0003 lower on ETTh1 MLP).'));
c.push(P('Under MAE the ranking agrees with MSE: WST is best or within 0.002 of the best in all four settings; Time-o1-style and DistDF-style are within about 1 % of MSE; FreDF-style improves on MSE by about 2–6 % in MAE terms. All eight settings (clean and contaminated) are in the paper (Table 2 there).'));
c.push(fig('fig3_test_mse_clean',480)); c.push(CAP('Figure 1. Test MSE of all losses (clean training, five seeds).'));

c.push(H1('4  Graphical Results'));
c.push(fig('fig1_validation_curves',400)); c.push(CAP('Figure 2. Validation curves: the Student-t loss keeps improving longer than MSE.'));
c.push(fig('fig4_test_mse_contaminated',440)); c.push(CAP('Figure 3. Test MSE under 10 % label contamination.'));
c.push(fig('fig5_learned_nu',330)); c.push(CAP('Figure 4. Learned degrees of freedom ν during training (heavy tails, ν ≈ 2.4–3.9).'));
c.push(fig('fig6_residual_correlation',430)); c.push(CAP('Figure 5. Forecast-residual correlation: raw (left, unchanged by the loss) versus whitened (right).'));
c.push(fig('fig10_extended_validation',480)); c.push(CAP('Figure 6. Change in test MSE versus MSE at horizons 96–336 and on ETTm1.'));

c.push(H1('5  Comparison with Existing Research'));
c.push(P('The only directly comparable published numbers we verified come from the FreDF paper (arXiv:2402.02399), which uses the same lookback of 96 and ETTh1; it reports H = 96 results for the iTransformer backbone. Other published numbers were not verified and are not quoted.'));
c.push(table([3000,1500,1500,CW-6000],['Method (ETTh1, H = 96)','MSE','MAE','Source'],[
 ['iTransformer (published)','0.390','0.409','FreDF paper, ablation table'],
 ['iTransformer + FreDF (published)','0.381','0.400','FreDF paper, ablation table'],
 ['DLinear + MSE (ours)','0.3901','0.4051','this work, 5 seeds'],
 ['DLinear + FreDF-style (ours)','0.3815','0.3953','this work, 5 seeds'],
 [{t:'DLinear + WST (ours)',bold:true},{t:'0.3771',bold:true},{t:'0.3897',bold:true},'this work, 5 seeds'],
],{size:17}));
c.push(CAP('Table 4. Comparison with published ETTh1 H = 96 results.'));
c.push(P('Our FreDF-style re-implementation reduces MSE by 2.2 % over MSE, close to the 2.3 % that FreDF reports for iTransformer (0.390 → 0.381), which supports that our baseline behaves like the published one. WST improves on it by a further 1.2 %. **Limitations of the comparison:** different backbone (DLinear/MLP vs iTransformer), our own training schedule, our own data pipeline, a single horizon, and only ETTh1 verified; the published ETTh2 and DLinear numbers could not be extracted reliably. The comparison is therefore indicative, not a leaderboard claim. Comparison with Time-o1, DistDF and QDF using their official code is future work.'));

c.push(H1('6  Ablation Studies'));
c.push(P('(a) Covariance structure inside the Student-t loss; (b) Student-t versus Gaussian; (c) AR order; (d) fixed training budget; (e) attempted fixes on ETTm1.'));
c.push(table([3000,1576,1576,1577,1577],['Loss (H = 96, clean)','ETTh1 DLinear','ETTh1 MLP','ETTh2 DLinear','ETTh2 MLP'], PD.ablation.map(r=>[r.loss.replace('Student-t, full Σ (WST-Loss)','Student-t, full Σ (WST)'),...r.cells]),{size:16}));
c.push(CAP('Table 5. Removing components of WST (five seeds): isotropic and diagonal Σ versus full Σ.'));
c.push(P('**Findings.** (i) On ETTh2 most of the gain comes from the Student-t likelihood (isotropic Σ already 0.3211 → 0.2953); on ETTh1 the full Σ matters (0.3814 → 0.3771). (ii) Replacing Student-t by Gaussian (WG) is competitive on ETTh1 but diverges on ETTh2 (Table 6). (iii) AR order: p = 2 (3 parameters) is within noise of p = 8 and of the full model (Table 7). (iv) The fixed-budget control narrows the gap to the baselines but WST stays best in three of four columns.'));
c.push(table([3000,1576,1576,1577,1577],['Loss (last epoch)','ETTh1 DLinear','ETTh1 MLP','ETTh2 DLinear','ETTh2 MLP'], PD.fixed.map(r=>[nm(r.loss).replace(' (ours)','').replace('-Loss','').replace('MSE (DF)','MSE').replace('-style',''),...r.cells.map((x,i)=>({t:x,bold:r.bold[i]}))]),{size:16}));
c.push(CAP('Table 6. Fixed training budget (mean ± sd).'));
c.push(table([2300,2300,1100,1100,1100,CW-7900],['Method','Compared with','Mean Δ (%)','Cells','Seeds','p'],
 PD.paired5.filter(r=>r[1]==='MSE'||r[1]==='FreDF-style'||r[1].startsWith('WST')).filter(r=>!r[0].startsWith('WST (ours')||r[1]==='MSE'||r[1]==='FreDF-style').map(r=>[nm(r[0].replace('ARST p=8','WST-AR(8)').replace(' (ours, v3)','').replace(' (ours, v2)','').replace(' (ours, v1)','')),nm(r[1].replace(' (ours, v1)','').replace(' (ours, v2)','')),r[2],`${r[3]}/${r[4]}`,`${r[5]}/${r[6]}`,r[7]==='0'?'<0.001':r[7]]),{size:16}));
c.push(CAP('Table 7. Paired comparison over 8 settings × 5 seeds (negative: first method better). p: Wilcoxon, uncorrected.'));
c.push(table([2900,2400,2200,CW-7500],['ETTm1, H = 96 change','Loss','Test MSE','Δ vs MSE (%)'], FX.fix.map(r=>[r[0].replace('Reference (lr 1e-3, no change)','Reference'),nm(r[1]),r[2],r[3]]),{size:15}));
c.push(CAP('Table 8. Attempts to repair the ETTm1 failure (none made WST/WST-AR better than MSE).'));

c.push(H1('7  Results Analysis and Discussion'));
c.push(P('**Does it address the research gap?** The gap identified in Phases 1–2 was that standard losses ignore both the correlation among horizon errors and their heavy tails, without a principled treatment of either. The results support this partially: the Student-t family lowers test MSE by about 5 % relative to MSE in 40 of 40 paired runs and by 1.1–1.7 % relative to our FreDF-style loss, with larger gains at longer horizons (up to 21–23 % at H = 336 on ETTh2 DLinear, where MSE is itself unstable) and under label contamination. Theory (bounded, redescending influence; exact AR whitening; d/(2n) parameter cost) explains the robustness and the parsimony.'));
c.push(P('**Strengths.** Zero inference cost; three covariance models trading parameters for flexibility; 3 parameters (AR(2)) match 4,656; consistent paired evidence; every claim reproducible from the code.'));
c.push(P('**Limitations.** (1) ETTm1 H = 96 is a counter-example whose cause we did not identify; the validation-based selection is post hoc. (2) The learned covariance does not reduce raw-residual correlation (0.213 vs 0.215 on ETTh1), so gains probably come from gradient weighting and stability rather than better dependence modelling; this is a hypothesis, not demonstrated. (3) Baselines are simplified, untuned re-implementations; comparison with published work is limited to one verified number pair. (4) Small scope: three datasets, two simple backbones, input length 96. (5) Novelty is not formally verified; the closest works (QDF, correlated-error forecasting) should be compared in detail.'));
c.push(P('**Next steps.** Weather/Electricity/Traffic; stronger backbones; official baseline code; validation-likelihood early stopping.'));
c.push(H1('Deliverables'));
c.push(P('Code and results are in the supplied code package (loss library, experiment scripts, result CSVs, figures) and in the two Colab notebooks (A: baseline, B: updated). The full paper (initial version v0.1) accompanies this report.'));
const header = new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: 'Phase 3 — Implementation and Experimental Evaluation', size: 16, italics: true, font: FONT, color: '666666' })] })] });
const doc = new Document({ creator:'A. Z. Kazmi', title:'Phase 3', styles:{default:{document:{run:{font:FONT,size:22}}}},
 numbering:{config:[{reference:'bul',levels:[{level:0,format:LevelFormat.BULLET,text:'•',alignment:AlignmentType.LEFT,style:{paragraph:{indent:{left:540,hanging:270}}}}]}]},
 sections:[{properties:{page:{size:{width:A4W,height:A4H},margin:{top:1300,bottom:1200,left:MARG,right:MARG}}},headers:{default:header},footers:{default:footer},children:c}]});
Packer.toBuffer(doc).then(b=>{fs.writeFileSync('/mnt/user-data/outputs/Phase3_Implementation_and_Evaluation.docx',b);console.log('ok');});
