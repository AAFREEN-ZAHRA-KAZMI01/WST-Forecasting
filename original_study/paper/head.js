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

