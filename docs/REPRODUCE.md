# Reproducing the results

## Option 1 — Kaggle (recommended, what the paper used)

1. Create a new notebook, **File → Import Notebook**, upload a notebook from `notebooks/`.
2. **Settings → Internet: On.** Accelerator: CPU is enough for A–E; **GPU T4 x2 (or P100) for F**.
3. Set `FULL = True` in the first cell of the experiment part (the quick setting runs in minutes).
4. **Save Version → Save & Run All (Commit)** so the run continues in the background (up to 12 h).
5. Download the output (`results_*` folders / zip) and copy the JSON files into `results/`.

Datasets are downloaded automatically: ETT from the ETDataset GitHub repository, Weather/Exchange/Electricity/Traffic from the Hugging Face mirror `thuml/Time-Series-Library` (Kaggle datasets cannot be attached in commit mode, so the notebooks fall back to Hugging Face automatically).

### Long jobs (Notebook F)

The full TSLib grid is 384 runs (≈17–22 GPU-hours), more than one 12-hour Kaggle session:

| Session | `BACKBONES` | approx. time |
|---|---|---|
| 1 | `["DLinear", "iTransformer"]` | 3–4.5 h |
| 2 | `["PatchTST"]` | 7–10 h |
| 3 | `["TimeMixer"]` | 5–7 h |

Every run is saved at once to `results_F/<backbone>_<dataset>_<H>_<loss>.json`. Attach the output of the previous session (**+ Add Input → Notebook Output**, or upload the zip as a dataset): runs already present are skipped. `TIME_BUDGET_H` stops starting new runs before Kaggle's 12-hour limit so that the output is always saved. The log must show `Loss: <name>` checks passing and different numbers for different losses.

## Option 2 — Google Colab

Upload a notebook, choose a GPU runtime for F, run all. Colab sessions disconnect when idle; keep the tab open or prefer Kaggle for F.

## Option 3 — local

```bash
pip install -r requirements.txt
mkdir -p data && for n in ETTh1 ETTh2 ETTm1 ETTm2; do
  wget -q -O data/$n.csv https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/$n.csv; done
jupyter lab notebooks/00_WST_Complete_Notebook.ipynb
```

The stand-alone scripts of Notebook E are in `scripts/experiments/` (`run_e.py`, `run_e_h720.py`, `run_e_syn.py`, `cost_e.py`, `analyze_e.py`); run them from a folder that contains `src/ettlib.py`, `src/e_lib.py` (on `PYTHONPATH`) and `data/`.

## Re-creating tables and figures

```bash
python scripts/analyze_results.py        # results/summary/*.csv, docs/RESULTS.md, figures/fig_bench_rank.png, figures/fig_tslib_heat.png
```

The paper itself compiles on Overleaf from `paper/latex/` (pdfLaTeX + BibTeX, IEEEtran).

## Determinism

JAX runs on CPU are deterministic up to multi-threading effects (a re-execution of 13 stored runs reproduced 11 exactly and two within 7.5e-5 in test MSE). TSLib runs use the library's fixed seed 2021; GPU kernels can cause small run-to-run differences.
