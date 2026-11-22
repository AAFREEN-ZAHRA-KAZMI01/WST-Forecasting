"""Post-process the pandoc docx: Times New Roman everywhere (incl. headings/theme fonts), full-width tables, three-line borders, centred figures."""
import sys
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
d = Document(sys.argv[1])
def fix_rfonts(el):
    rpr = el.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None: rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"): rf.set(qn(a), "Times New Roman")
for st in d.styles:
    if st.type in (1, 2):
        try: fix_rfonts(st.element); st.font.color.rgb = RGBColor(0, 0, 0)
        except Exception: pass
W = Cm(17.0)
for t in d.tables:
    tblPr = t._tbl.tblPr
    tw = tblPr.find(qn("w:tblW"))
    tw = tw if tw is not None else OxmlElement("w:tblW"); tw.set(qn("w:type"), "pct"); tw.set(qn("w:w"), "5000")
    if tw.getparent() is None: tblPr.append(tw)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "autofit"); tblPr.append(lay)
    jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "center"); tblPr.append(jc)
    # grid: scale to full width proportionally
    grid = t._tbl.tblGrid; cols = grid.findall(qn("w:gridCol"))
    ws = [int(c.get(qn("w:w")) or 0) for c in cols]
    if len(set(ws)) == 1 and len(cols) > 1:
        # pandoc gave equal widths: weight columns by their average text length
        n = len(cols); acc = [0.0] * n; cnt = [0] * n; mw = [0] * n
        for row in t.rows:
            tcs = row._tr.findall(qn("w:tc"))
            if len(tcs) != n: continue
            for j, tc in enumerate(tcs):
                txt = "".join(x.text or "" for x in tc.iter(qn("w:t")))
                acc[j] += len(txt); cnt[j] += 1
                mw[j] = max([mw[j]] + [len(w) for w in txt.split()])
        ws = [max(6.5, (acc[j] / max(cnt[j], 1)) ** 0.85, 1.1 * mw[j]) for j in range(n)]
    tot = sum(ws) or 1
    new_w = [int(w / tot * W.twips) for w in ws]
    for c, w in zip(cols, new_w): c.set(qn("w:w"), str(w))
    if len(set(new_w)) > 1:
        for row in t.rows:
            tcs = row._tr.findall(qn("w:tc"))
            if len(tcs) != len(new_w): continue
            for tc, w in zip(tcs, new_w):
                tcPr = tc.get_or_add_tcPr(); tcw = tcPr.find(qn("w:tcW"))
                if tcw is None: tcw = OxmlElement("w:tcW"); tcPr.insert(0, tcw)
                tcw.set(qn("w:w"), str(w)); tcw.set(qn("w:type"), "dxa")
    # three-line borders
    b = OxmlElement("w:tblBorders")
    for side, sz in (("top", 12), ("bottom", 12), ("insideH", 0), ("insideV", 0), ("left", 0), ("right", 0)):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "single" if sz else "nil"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000"); b.append(e)
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None: tblPr.remove(old)
    tblPr.append(b)
    if len(t.rows):
        for cell in t.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr(); bd = OxmlElement("w:tcBorders"); e = OxmlElement("w:bottom")
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "6"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000"); bd.append(e); tcPr.append(bd)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0)
                for r in p.runs: r.font.size = Pt(8)
for p in d.paragraphs:
    if p._p.xpath(".//w:drawing"): p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if p.style.name in ("Image Caption", "Table Caption", "Caption"):
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
# move the citeproc bibliography (appended at the end) to directly after the "References" heading
body = d.element.body
head = next((p for p in d.paragraphs if p.text.strip() == "References" and p.style.name.startswith("Heading")), None)
bib = [p._p for p in d.paragraphs if p.style.name == "Bibliography"]
if head is not None and bib:
    anchor = head._p
    for el in bib:
        anchor.addnext(el); anchor = el
d.save(sys.argv[2]); print("saved", len(bib), "references moved")
