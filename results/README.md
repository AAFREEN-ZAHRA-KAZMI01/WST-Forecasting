# Results

One JSON file per training run, exactly as written by the notebooks on Kaggle.

| Folder | Runs | Content | Key fields |
|---|---|---|---|
| `notebook_C/results_main` | 140 | main comparison: ETTh1/ETTh2 × DLinear/MLP × 7 losses × 5 seeds | `dataset, model, loss, seed, test_mse, test_mae, best_val_mse, epochs_run, best_epoch, time_s, hist` |
| `notebook_C/results_rob` | 30 | 10 % Gaussian / Cauchy label noise (ETTh1, DLinear) | + `kind` |
| `notebook_C/results_tune` | 144 | learning rate × patience tuning | + `lr, pat` |
| `notebook_C/results_up` | 480 | eight-dataset benchmark, DLinear ± RevIN, 10 losses, 3 seeds | as above |
| `notebook_D/results_abl` | 500 | ablation blocks A–G (`setting` = clean / contam / fixed) | + `setting`, learned ν in `hist` |
| `notebook_F/results_F` | 347 | Time-Series-Library (iTransformer, PatchTST, TimeMixer, DLinear), H ∈ {96, 192, 336, 720} | `model, dataset, horizon, loss, mse, mae, seconds, script, gpu` |
| `complete_notebook/` | — | Kaggle run of `00_WST_Complete_Notebook` (incl. Notebook E outputs `results_e*`, cost `results_e_cost.csv`) | |
| `kaggle_output_figures/` | — | figures produced inside the Kaggle runs | |
| `summary/` | — | CSV tables written by `scripts/analyze_results.py` | |

The ≈1,400 runs of the original study are in `original_study/`.
