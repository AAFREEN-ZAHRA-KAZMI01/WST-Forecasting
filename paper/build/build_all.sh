#!/bin/bash
# rebuild PDF (LaTeX), Word (IEEE layout) and the Overleaf zip from main_src.tex + tables + figures
set -e
cd /home/claude/phase4
python3 make_new.py >/dev/null
python3 fix_figs.py
python3 assemble.py
(cd paper && latexmk -pdf -interaction=nonstopmode main.tex > build.log 2>&1)
python3 to_word.py >/dev/null
cd word
pandoc word.tex -f latex -o paper.docx --reference-doc=reference.docx --resource-path=../paper --citeproc --bibliography=../paper/refs.bib --csl=/tmp/csl/ieee.csl 2> pandoc.log
python3 ../post_docx.py paper.docx paper_final.docx >/dev/null
python3 ../post_docx_ieee.py paper_final.docx paper_ieee.docx ../paper/main.tex
soffice --headless --convert-to pdf paper_ieee.docx >/dev/null 2>&1
echo built
