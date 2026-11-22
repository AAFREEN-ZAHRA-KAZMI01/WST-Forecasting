"""Give the Word version the layout of the Overleaf (IEEEtran) paper: US-letter page with IEEE margins, title block in one
column, body in two columns, wide tables/figures (table*/figure* in LaTeX) as full-width blocks, IEEE heading numbering,
running header with page number. Usage: python3 post_docx_ieee.py in.docx out.docx main.tex"""
import sys, re, copy
from docx import Document
from docx.shared import Pt, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

src, dst, tex = sys.argv[1], sys.argv[2], sys.argv[3]
d = Document(src); body = d.element.body
TW = 1440                                   # twips per inch
PAGE_W, PAGE_H = int(8.5 * TW), int(11 * TW)
ML = MR = int(0.625 * TW); MT = int(0.75 * TW); MB = int(1.0 * TW)
TEXT_W = PAGE_W - ML - MR; GAP = int(0.25 * TW); COL_W = (TEXT_W - GAP) // 2

# ---------------- which floats are wide: order of figure/table environments in the LaTeX source
t = open(tex).read()
app_i = t.index("\\section{Additional results}")                 # this appendix is \onecolumn in LaTeX: all its floats are wide
envs = [(m.group(1), m.start()) for m in re.finditer(r"\\begin\{(figure\*?|table\*?)\}", t)]
fig_wide = [e.endswith("*") or pos > app_i and pos < t.index("\\section{Mechanism analysis}") or "width=\\textwidth" in t[pos:pos + 300] for e, pos in envs if e.startswith("figure")]
tab_wide = [e.endswith("*") or (pos > app_i and pos < t.index("\\section{Mechanism analysis}")) for e, pos in envs if e.startswith("table")]

def style_of(el):
    ppr = el.find(qn("w:pPr"))
    if ppr is None or ppr.find(qn("w:pStyle")) is None: return ""
    return ppr.find(qn("w:pStyle")).get(qn("w:val"))
def text_of(el): return "".join(x.text or "" for x in el.iter(qn("w:t")))
def is_pic(el): return el.tag == qn("w:p") and bool(list(el.iter(qn("w:drawing"))))

def sectpr(cols, first=False):
    s = OxmlElement("w:sectPr")
    if not first:
        ty = OxmlElement("w:type"); ty.set(qn("w:val"), "continuous"); s.append(ty)
    pg = OxmlElement("w:pgSz"); pg.set(qn("w:w"), str(PAGE_W)); pg.set(qn("w:h"), str(PAGE_H)); s.append(pg)
    mg = OxmlElement("w:pgMar")
    for k, v in (("top", MT), ("right", MR), ("bottom", MB), ("left", ML), ("header", int(0.4 * TW)), ("footer", int(0.4 * TW)), ("gutter", 0)):
        mg.set(qn(f"w:{k}"), str(v))
    s.append(mg)
    c = OxmlElement("w:cols"); c.set(qn("w:num"), str(cols)); c.set(qn("w:space"), str(GAP)); s.append(c)
    return s
def put_sect(p_el, cols):
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None: ppr = OxmlElement("w:pPr"); p_el.insert(0, ppr)
    old = ppr.find(qn("w:sectPr"))
    if old is not None: ppr.remove(old)
    ppr.append(sectpr(cols))
def has_sect(el):
    ppr = el.find(qn("w:pPr")) if el.tag == qn("w:p") else None
    return ppr is not None and ppr.find(qn("w:sectPr")) is not None
def empty_par():
    p = OxmlElement("w:p"); ppr = OxmlElement("w:pPr"); sp = OxmlElement("w:spacing"); sp.set(qn("w:before"), "0"); sp.set(qn("w:after"), "0")
    sp.set(qn("w:line"), "120"); sp.set(qn("w:lineRule"), "exact"); ppr.append(sp); p.append(ppr); return p

# ---------------- collect float groups in document order
children = list(body.iterchildren())
groups = []            # (start_el, end_el, kind, wide)
fi = ti = 0
for i, el in enumerate(children):
    if is_pic(el) and style_of(el) == "CaptionedFigure":
        cap = children[i + 1] if i + 1 < len(children) and style_of(children[i + 1]) == "ImageCaption" else el
        groups.append((el, cap, "fig", fig_wide[fi] if fi < len(fig_wide) else False)); fi += 1
    elif el.tag == qn("w:tbl"):
        cap = children[i - 1] if style_of(children[i - 1]) == "TableCaption" else el
        groups.append((cap, el, "tab", tab_wide[ti] if ti < len(tab_wide) else False)); ti += 1
assert fi == len(fig_wide) and ti == len(tab_wide), (fi, len(fig_wide), ti, len(tab_wide))

# ---------------- sizes: narrow floats to the column width, wide ones to the text width
def cell_text(tc): return "".join(x.text or "" for x in tc.iter(qn("w:t"))).strip()
def scale_table(tbl, width, size):
    grid = tbl.find(qn("w:tblGrid")); cols = grid.findall(qn("w:gridCol")); n = len(cols)
    cw = size * 0.5 * 20                                 # average character width in twips at this font size
    need = [0.0] * n; soft = [0.0] * n
    for tr in tbl.findall(qn("w:tr")):
        tcs = tr.findall(qn("w:tc"))
        if len(tcs) != n: continue
        for j, tc in enumerate(tcs):
            t_ = cell_text(tc); L = len(t_)
            longest = max([len(w) for w in t_.split()] + [0])
            need[j] = max(need[j], (longest + 1.5) * cw)             # a word must never be split
            soft[j] = max(soft[j], (min(L, 34) + 1.5) * cw)          # preferred: whole cell on one line (long text may wrap)
    base = sum(need)
    if sum(soft) <= width: ws = [s_ + (width - sum(soft)) * s_ / sum(soft) for s_ in soft]
    elif base <= width: ws = [nd + (width - base) * (sf - nd) / max(sum(soft) - base, 1) for nd, sf in zip(need, soft)]
    else: ws = [nd * width / base for nd in need]
    new = [max(240, int(w)) for w in ws]
    for c, w in zip(cols, new): c.set(qn("w:w"), str(w))
    for tr in tbl.findall(qn("w:tr")):
        tcs = tr.findall(qn("w:tc"))
        for j, tc in enumerate(tcs):
            tcPr = tc.find(qn("w:tcPr"))
            if tcPr is None: tcPr = OxmlElement("w:tcPr"); tc.insert(0, tcPr)
            span = tcPr.find(qn("w:gridSpan")); k = int(span.get(qn("w:val"))) if span is not None else 1
            if len(tcs) == n:
                tcw = tcPr.find(qn("w:tcW"))
                if tcw is None: tcw = OxmlElement("w:tcW"); tcPr.insert(0, tcw)
                tcw.set(qn("w:w"), str(new[j])); tcw.set(qn("w:type"), "dxa")
            if len(cell_text(tc)) <= 14 and tcPr.find(qn("w:noWrap")) is None:
                tcPr.append(OxmlElement("w:noWrap"))
    tblPr = tbl.find(qn("w:tblPr")); tw = tblPr.find(qn("w:tblW"))
    if tw is None: tw = OxmlElement("w:tblW"); tblPr.append(tw)
    tw.set(qn("w:type"), "dxa"); tw.set(qn("w:w"), str(sum(new)))
    lay = tblPr.find(qn("w:tblLayout"))
    if lay is None: lay = OxmlElement("w:tblLayout"); tblPr.append(lay)
    lay.set(qn("w:type"), "fixed")
    mar = tblPr.find(qn("w:tblCellMar"))
    if mar is not None: tblPr.remove(mar)
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), "45"); e.set(qn("w:type"), "dxa"); mar.append(e)
    tblPr.append(mar)
def font_table(tbl, size):
    for pp in tbl.iter(qn("w:p")):
        ppr = pp.find(qn("w:pPr"))
        if ppr is None: ppr = OxmlElement("w:pPr"); pp.insert(0, ppr)
        sp = ppr.find(qn("w:spacing"))
        if sp is None: sp = OxmlElement("w:spacing"); ppr.append(sp)
        sp.set(qn("w:before"), "0"); sp.set(qn("w:after"), "0"); sp.set(qn("w:line"), "240"); sp.set(qn("w:lineRule"), "auto")
        ind = ppr.find(qn("w:ind"))
        if ind is not None: ppr.remove(ind)
    for r in tbl.iter(qn("w:r")):
        rpr = r.find(qn("w:rPr"))
        if rpr is None: rpr = OxmlElement("w:rPr"); r.insert(0, rpr)
        for tag in ("w:sz", "w:szCs"):
            e = rpr.find(qn(tag))
            if e is None: e = OxmlElement(tag); rpr.append(e)
            e.set(qn("w:val"), str(int(size * 2)))
def scale_pic(p_el, width_twips):
    maxemu = int(width_twips / TW * 914400)
    for ext in p_el.iter(qn("wp:extent")):
        cx, cy = int(ext.get("cx")), int(ext.get("cy"))
        if cx > maxemu:
            f = maxemu / cx; ext.set("cx", str(maxemu)); ext.set("cy", str(int(cy * f)))
            for a in p_el.iter(qn("a:ext")):
                if a.get("cx"): a.set("cx", str(maxemu)); a.set("cy", str(int(cy * f)))
groups = [(a, b, k, w or (k == "tab" and len(b.find(qn("w:tblGrid")).findall(qn("w:gridCol"))) >= 6)) for a, b, k, w in groups]
def keep_next(p_el):
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None: ppr = OxmlElement("w:pPr"); p_el.insert(0, ppr)
    if ppr.find(qn("w:keepNext")) is None: ppr.insert(1 if ppr.find(qn("w:pStyle")) is not None else 0, OxmlElement("w:keepNext"))
for s_el, e_el, kind, wide in groups:
    if s_el.tag == qn("w:p"): keep_next(s_el)                      # caption stays with its table, picture with its caption
    if kind == "tab":
        for tr in e_el.findall(qn("w:tr"))[:-1]:
            for pp in tr.iter(qn("w:p")): keep_next(pp)
for s_el, e_el, kind, wide in groups:
    if kind == "tab":
        sz = 7.5 if wide else 7.5
        font_table(e_el, sz); scale_table(e_el, TEXT_W if wide else COL_W, sz)
    else:
        scale_pic(s_el, int(TEXT_W * 0.92) if wide else COL_W)

# ---------------- sections: title block (1 col) | body (2 cols) with full-width blocks for wide floats
idx_terms = next(el for el in body.iterchildren() if el.tag == qn("w:p") and text_of(el).startswith("Index Terms"))
put_sect(idx_terms, 1)
for s_el, e_el, kind, wide in groups:
    if not wide: continue
    prev = s_el.getprevious()
    if prev is not None and not has_sect(prev):
        if prev.tag != qn("w:p"):
            ep = empty_par(); prev.addnext(ep); prev = ep
        put_sect(prev, 2)
    end = e_el
    if end.tag != qn("w:p"):
        ep = empty_par(); end.addnext(ep); end = ep
    put_sect(end, 1)
final = body.find(qn("w:sectPr"))
if final is not None: body.remove(final)
body.append(sectpr(2))
# a "continuous" section must not start a new page; the final sectPr keeps the continuous type as well
final = body.find(qn("w:sectPr")); ty = OxmlElement("w:type"); ty.set(qn("w:val"), "continuous"); final.insert(0, ty)

# ---------------- IEEE heading numbering, fonts and justification
def roman(n):
    out = ""
    for v, r in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v: out += r; n -= v
    return out
h1 = h2 = 0; app = False
UNNUM = ("Declarations", "Acknowledgment", "References")
for p in d.paragraphs:
    st = p.style.name
    if st == "Heading 1":
        txt = p.text.strip()
        if txt.startswith("Appendix"): app = True; h2 = 0
        elif txt not in UNNUM and not app:
            h1 += 1; h2 = 0
            p.runs[0].text = f"{roman(h1)}. " + p.runs[0].text if p.runs else None
        else: h2 = 0
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs: r.font.size = Pt(10); r.font.small_caps = True; r.font.bold = False
    elif st == "Heading 2":
        h2 += 1
        if p.runs: p.runs[0].text = f"{chr(64 + h2)}. " + p.runs[0].text
        for r in p.runs: r.font.size = Pt(10); r.font.italic = True; r.font.bold = False
    elif st == "Heading 3":
        for r in p.runs: r.font.size = Pt(10); r.font.italic = True; r.font.bold = False
    elif st in ("Body Text", "First Paragraph", "Compact", "Bibliography"):
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for r in p.runs:
            if r.font.size is None or r.font.size > Pt(10): r.font.size = Pt(10)
    elif st in ("Abstract",):
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for r in p.runs: r.font.size = Pt(9); r.font.bold = True
    elif st in ("Image Caption", "Table Caption"):
        for r in p.runs: r.font.size = Pt(8)
for name in ("Body Text", "First Paragraph", "Compact"):
    try:
        st = d.styles[name]; st.font.size = Pt(10); st.paragraph_format.space_after = Pt(2); st.paragraph_format.first_line_indent = Pt(10)
    except KeyError: pass
try: d.styles["Title"].font.size = Pt(22)
except KeyError: pass

# ---------------- running header with page number (all sections share the first section's header)
sec0 = d.sections[0]
hdr = sec0.header; hp = hdr.paragraphs[0] if hdr.paragraphs else hdr.add_paragraph()
hp.text = ""
r = hp.add_run("MATHEMATICAL FOUNDATIONS FOR AI — RESEARCH PROJECT, FAST-NUCES, NOVEMBER 2026\t\t"); r.font.size = Pt(7.5)
fld_r = hp.add_run(); fld_r.font.size = Pt(8)
for kind, val in (("begin", None), ("instr", " PAGE "), ("separate", None), ("text", "1"), ("end", None)):
    if kind == "instr":
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = val; fld_r._r.append(it)
    elif kind == "text":
        tt = OxmlElement("w:t"); tt.text = val; fld_r._r.append(tt)
    else:
        fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); fld_r._r.append(fc)
ppr = hp._p.get_or_add_pPr(); tabs = OxmlElement("w:tabs")
for pos, al in ((TEXT_W // 2, "center"), (TEXT_W, "right")):
    tb = OxmlElement("w:tab"); tb.set(qn("w:val"), al); tb.set(qn("w:pos"), str(pos)); tabs.append(tb)
ppr.append(tabs)
d.save(dst); print("IEEE layout:", sum(1 for g in groups if g[3]), "wide floats,", sum(1 for g in groups if not g[3]), "column floats")
