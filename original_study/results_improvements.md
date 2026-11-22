## Mean test MSE (3 seeds) of the improved variants

### Rule: early stopping (patience 3)

| setting | col | WST (orig) | 1: spectral Σ | 1+4: spectral Σ + smooth prior | 4: regularised full Σ | 3: WST + 30-ep cosine | 1+3+4 combined | 4: regularised Gaussian (WG) |
|---|---|---|---|---|---|---|---|---|
| clean | ETTh1 DLinear | 0.3771 | 0.3807 | 0.3808 | 0.3781 | **0.3762** | 0.3807 | 0.3804 |
| clean | ETTh1 MLP | 0.3783 | 0.3775 | 0.3779 | 0.3780 | 0.3777 | 0.3774 | **0.3771** |
| clean | ETTh2 DLinear | 0.2911 | 0.2892 | 0.2890 | 0.2906 | 0.2900 | **0.2888** | 0.3241 |
| clean | ETTh2 MLP | 0.2868 | 0.2796 | 0.2795 | 0.2875 | 0.2867 | **0.2792** | 0.2887 |
| contam | ETTh1 DLinear | 0.3774 | 0.3809 | 0.3809 | 0.3783 | **0.3769** | 0.3809 | 0.3864 |
| contam | ETTh1 MLP | 0.3782 | 0.3781 | 0.3782 | 0.3779 | **0.3778** | 0.3781 | 0.3868 |
| contam | ETTh2 DLinear | 0.2905 | 0.2895 | **0.2889** | 0.2908 | 0.2904 | 0.2893 | 0.3236 |
| contam | ETTh2 MLP | 0.2880 | 0.2801 | 0.2800 | 0.2876 | 0.2879 | **0.2797** | 0.2950 |

### Rule: last epoch (no validation selection)

| setting | col | WST (orig) | 1: spectral Σ | 1+4: spectral Σ + smooth prior | 4: regularised full Σ | 3: WST + 30-ep cosine | 1+3+4 combined | 4: regularised Gaussian (WG) |
|---|---|---|---|---|---|---|---|---|
| clean | ETTh1 DLinear | 0.3773 | 0.3797 | 0.3799 | 0.3787 | **0.3762** | 0.3789 | 0.3792 |
| clean | ETTh1 MLP | 0.3782 | 0.3766 | **0.3765** | 0.3774 | 0.3777 | 0.3770 | 0.3770 |
| clean | ETTh2 DLinear | 0.2911 | 0.2894 | **0.2893** | 0.2907 | 0.2900 | 0.2897 | 8.1501 |
| clean | ETTh2 MLP | 0.2869 | **0.2809** | 0.2812 | 0.2878 | 0.2859 | 0.2811 | 2.3130 |
| contam | ETTh1 DLinear | 0.3778 | 0.3799 | 0.3801 | 0.3791 | **0.3766** | 0.3789 | 0.3872 |
| contam | ETTh1 MLP | 0.3782 | 0.3766 | **0.3766** | 0.3773 | 0.3778 | 0.3769 | 0.3873 |
| contam | ETTh2 DLinear | 0.2905 | 0.2896 | **0.2896** | 0.2908 | 0.2906 | 0.2901 | 0.3402 |
| contam | ETTh2 MLP | 0.2877 | **0.2811** | 0.2816 | 0.2877 | 0.2874 | 0.2813 | 0.3021 |

## Average change vs the original WST (negative = better)

| rule                                 | variant                        |   mean_pct_vs_wst |   settings_better |   n |   worst_pct |   best_pct |
|:-------------------------------------|:-------------------------------|------------------:|------------------:|----:|------------:|-----------:|
| early stopping (patience 3)          | 1: spectral Σ                  |             -0.58 |                 6 |   8 |        0.97 |      -2.75 |
| early stopping (patience 3)          | 1+4: spectral Σ + smooth prior |             -0.59 |                 5 |   8 |        0.99 |      -2.76 |
| early stopping (patience 3)          | 4: regularised full Σ          |              0.04 |                 4 |   8 |        0.28 |      -0.17 |
| early stopping (patience 3)          | 3: WST + 30-ep cosine          |             -0.14 |                 8 |   8 |       -0.02 |      -0.39 |
| early stopping (patience 3)          | 1+3+4 combined                 |             -0.63 |                 6 |   8 |        0.97 |      -2.87 |
| early stopping (patience 3)          | 4: regularised Gaussian (WG)   |              3.88 |                 1 |   8 |       11.42 |      -0.33 |
| last epoch (no validation selection) | 1: spectral Σ                  |             -0.61 |                 6 |   8 |        0.65 |      -2.31 |
| last epoch (no validation selection) | 1+4: spectral Σ + smooth prior |             -0.58 |                 6 |   8 |        0.71 |      -2.15 |
| last epoch (no validation selection) | 4: regularised full Σ          |              0.06 |                 4 |   8 |        0.37 |      -0.26 |
| last epoch (no validation selection) | 3: WST + 30-ep cosine          |             -0.20 |                 7 |   8 |        0.05 |      -0.39 |
| last epoch (no validation selection) | 1+3+4 combined                 |             -0.60 |                 6 |   8 |        0.42 |      -2.23 |
| last epoch (no validation selection) | 4: regularised Gaussian (WG)   |            429.11 |                 1 |   8 |     2699.41 |      -0.31 |
