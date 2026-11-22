# Paper build pipeline

These are the scripts that produced `paper/latex/` and the PDF/Word files. They were run on the original build machine, so they contain absolute paths (`/home/claude/phase4/...` for the paper, `/home/claude/phase2/...` for `original_study/`, `.../new_results/...` for `results/`); adjust these paths before re-running.

| Script | Role |
|---|---|
| `main_src.tex` | paper source with `\input{tables/...}` placeholders |
| `make_tables.py` | tables of the original study from `original_study/*.csv` |
| `make_new.py` | tables and figures of the Kaggle re-executions (benchmark, TSLib, ablation re-run, cost) from the raw JSON files |
| `arch.py`, `figs_extra.py`, `qual.py`, `perstep.py` | architecture diagram, extra figures, qualitative forecasts, per-step errors |
| `repro_check.py` | re-executes stored runs in fresh processes and compares them |
| `fix_figs.py` | flattens transparency and limits figure width (Overleaf compile time) |
| `assemble.py` | inlines the tables into `main.tex` |
| `to_word.py`, `post_docx.py`, `post_docx_ieee.py` | LaTeX → pandoc-friendly LaTeX → DOCX → IEEE two-column Word layout |
| `update_text.py` | the scripted edit that integrated the Kaggle results into the text (numbers read from `numbers_new.json`) |
| `build_all.sh` | runs everything: tables, figures, PDF, Word |
| `numbers.json`, `numbers_new.json` | every number quoted in the text, written by the table scripts |
