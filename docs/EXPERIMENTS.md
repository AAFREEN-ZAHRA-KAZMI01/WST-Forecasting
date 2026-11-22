# Experiment catalogue

Each experiment answers one of the research gaps of the paper (Section II-F):

- **G1** decorrelation beyond the Gaussian case; no protection against heavy-tailed labels
- **G2** no unified, theory-backed objective
- **G3** mixing weights tuned per dataset without a principle
- **G4** risk bounds for dependent, non-stationary data (out of scope)
- **G5** narrow evaluation (few datasets/backbones, uneven statistics, no robustness, calibration or cost)

| # | Experiment | Design | Runs | Gap | Notebook | Result (short) |
|---|---|---|---|---|---|---|
| E1 | Main comparison vs official base-paper losses | ETTh1/ETTh2 × DLinear/MLP × 7 losses × 5 seeds, paired Wilcoxon, Holm, bootstrap CI | 140 | G1, G5 | C | WST-AR(2) −5.06 % vs MSE, −2.94 % vs Time-o1†, −5.02 % vs DistDF† (20/20); on par with FreDF† |
| E2 | Fair tuning | each method tunes its own hyper-parameter on validation MSE; also lr × patience tuning | 144 (+ paper study) | G3, G5 | C, E | WST variants beat tuned baselines (paper Table VI) |
| E3 | Label contamination | Gaussian / Cauchy noise on 10 % / 30 % of training windows | 30 (+ paper study) | G1 | C, E | 10 % Cauchy: MSE 0.678, FreDF† 0.408, WST-AR(2) 0.379 |
| E4 | Probabilistic forecasts | NLL, CRPS, coverage 50–95 %, calibration error, interval width | (Notebook E) | G5 | E | lowest CRPS (0.288 vs 0.293 FreDF†) |
| E5 | Generalisation | ETTm2, Exchange, Electricity; H = 192/336/720; PatchTST-style backbone | (Notebook E) | G5 | E | gains grow with the horizon on ETTh2 |
| E6 | Synthetic ground truth | AR(2)-t errors with known κ = (0.8, −0.3), ν ∈ {3, 6, ∞} | (Notebook E) | G2 | E | κ̂ ≈ (0.80, −0.30); ν̂ tracks the truth; full model not identifiable |
| E7 | Ablation A–G | likelihood × covariance, ν, log-det, AR order, contamination, fixed budget, seasonal factor | 500 | G1–G3 | D | Student-t is the main driver; AR(2) suffices; SAR no gain |
| E8 | Eight-dataset benchmark | 8 datasets × {DLinear, DLinear+RevIN} × 10 losses (incl. PS, DBLoss) × 3 seeds, Friedman | 480 | G5 | C | AR(2)+WC best average rank in both settings |
| E9 | Warm-start / cool-down protocol | +W and +WC variants of WST-AR(2) | (in E8, E10) | G3 | C, F | rank 5.33 → 4.35 → 3.62 (DLinear); fixes ETTm1 failure in TSLib |
| E10 | State-of-the-art backbones | official TSLib scripts; iTransformer, PatchTST, TimeMixer, DLinear; 4 losses; H ∈ {96..720} | 347 | G5 | F | rank 1.87/4; −2.87 % vs MSE, −2.47 % vs FreDF over 84 settings |
| E11 | Training cost | ms per step, banded AR implementation | — | G5 | complete | WST-AR(2) 1.61× MSE per step |

Run counts refer to the Kaggle re-executions stored in `results/`; the original study (≈1,400 runs) used the same code.
