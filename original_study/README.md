# Original study (Phases 2–4, ≈1,400 runs)

This folder contains the code, raw per-run results and analysis outputs of the original study that produced the tables of the paper which are not regenerated from the Kaggle re-executions (main tables V–IX, robustness, probabilistic scores, synthetic study, the first 560-run ablation, extended horizons and ETTm1 repair attempts). It was run on a 2-core CPU container with JAX.

| Item | Content |
|---|---|
| `ettlib.py`, `e_lib.py` | library version used for the original study (the current version is `src/ettlib.py`) |
| `run_*.py`, `analyze_*.py`, `chain*.sh` | experiment and analysis scripts (`run_cmp.py` main comparison, `run_abl.py` ablation, `run_e*.py` extended validation, `run_ext.py` horizons, `run_fix_m1*.py` ETTm1 repairs, …) |
| `verify_proofs.py`, `verify_new_theory.py`, `verify_ar.py` | numerical checks of the theorems and of the exact AR whitening (gradients, influence bound, Levinson recursion, banded inverse Cholesky) |
| `control_ols.py`, `diag_ettm1.py` | control experiments and the ETTm1 diagnosis |
| `results*/` | one JSON per training run (`results_cmp` main comparison, `results_abl` ablation, `results_e/*` extended validation blocks, `results_ext`, `results_fix`, `results_imp`) |
| `results_*.csv`, `results_*.md` | summary tables read by `paper/build/make_tables.py` |
| `figs/` | figures of the Phase 2–3 reports |
| `paper/`, `build_*.js`, `report_data.py` | builders of the Phase 2–3 report documents |
| `README_phase2.md` | the original README of this code package |

The paper build (`paper/build/make_tables.py`) reads the CSV files of this folder; the newer experiments are summarised by `scripts/analyze_results.py` from `results/`.
