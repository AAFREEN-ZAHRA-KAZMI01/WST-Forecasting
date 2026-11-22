### Mean test MSE, 3 seeds — early stopping (patience 3)

| setting | MSE | FreDF-style | Time-o1-style | WST (ours, v1) | Spectral-WST (ours, v2) | ARST p=8 (ours, v3) | AR-Gauss p=8 | ARST p=2 | ARST p=4 | ARST p=16 | ARST p=8 + 30ep cosine |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean · ETTh1 DLinear | 0.3889 | 0.3812 | 0.3829 | **0.3771** | 0.3807 | 0.3780 | 0.3807 | 0.3793 | 0.3787 | 0.3772 | 0.3780 |
| clean · ETTh1 MLP | 0.3864 | 0.3797 | 0.3813 | 0.3783 | **0.3775** | 0.3780 | 0.3783 | 0.3786 | 0.3784 | 0.3780 | 0.3776 |
| contam · ETTh1 DLinear | 0.3907 | 0.3820 | 0.3853 | **0.3774** | 0.3809 | 0.3781 | 0.3863 | 0.3792 | 0.3786 | 0.3778 | 0.3781 |
| contam · ETTh1 MLP | 0.3905 | 0.3800 | 0.3849 | 0.3782 | 0.3781 | 0.3781 | 0.3858 | 0.3787 | 0.3785 | 0.3782 | **0.3776** |
| clean · ETTh2 DLinear | 0.3281 | 0.2957 | 0.2980 | 0.2911 | 0.2892 | 0.2922 | 0.3318 | **0.2891** | 0.2903 | 0.2941 | 0.2914 |
| clean · ETTh2 MLP | 0.3007 | 0.2908 | 0.2934 | 0.2868 | **0.2796** | 0.2868 | 0.2885 | 0.2844 | 0.2858 | 0.2880 | 0.2860 |
| contam · ETTh2 DLinear | 0.3262 | 0.2972 | 0.3008 | 0.2905 | 0.2895 | 0.2916 | 0.3103 | **0.2888** | 0.2898 | 0.2934 | 0.2911 |
| contam · ETTh2 MLP | 0.3022 | 0.2896 | 0.2943 | 0.2880 | **0.2801** | 0.2867 | 0.2939 | 0.2843 | 0.2852 | 0.2882 | 0.2864 |

### Mean test MSE, 3 seeds — last epoch

| setting | MSE | FreDF-style | Time-o1-style | WST (ours, v1) | Spectral-WST (ours, v2) | ARST p=8 (ours, v3) | AR-Gauss p=8 | ARST p=2 | ARST p=4 | ARST p=16 | ARST p=8 + 30ep cosine |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean · ETTh1 DLinear | – | – | – | 0.3773 | 0.3797 | 0.3782 | 0.3782 | 0.3793 | 0.3787 | 0.3776 | **0.3772** |
| clean · ETTh1 MLP | – | – | – | 0.3782 | **0.3766** | 0.3779 | 0.3782 | 0.3784 | 0.3782 | 0.3781 | 0.3776 |
| contam · ETTh1 DLinear | – | – | – | 0.3778 | 0.3799 | 0.3784 | 0.3870 | 0.3796 | 0.3789 | 0.3779 | **0.3773** |
| contam · ETTh1 MLP | – | – | – | 0.3782 | **0.3766** | 0.3779 | 0.3861 | 0.3785 | 0.3782 | 0.3781 | 0.3776 |
| clean · ETTh2 DLinear | – | – | – | 0.2911 | 0.2894 | 0.2922 | 0.3318 | **0.2891** | 0.2903 | 0.2941 | 0.2914 |
| clean · ETTh2 MLP | – | – | – | 0.2869 | **0.2809** | 0.2864 | 0.2885 | 0.2841 | 0.2853 | 0.2880 | 0.2857 |
| contam · ETTh2 DLinear | – | – | – | 0.2905 | 0.2896 | 0.2916 | 0.3221 | **0.2888** | 0.2898 | 0.2934 | 0.2912 |
| contam · ETTh2 MLP | – | – | – | 0.2877 | **0.2811** | 0.2861 | 0.2987 | 0.2840 | 0.2850 | 0.2876 | 0.2854 |

### Paired comparisons (per-seed % change of the first method relative to the second; negative = first is better)

| rule           | method                  | vs                      |   mean_pct |   cells_better |   n_cells |   seeds_better |   n_pairs |   wilcoxon_p |   best_cell |   worst_cell |
|:---------------|:------------------------|:------------------------|-----------:|---------------:|----------:|---------------:|----------:|-------------:|------------:|-------------:|
| early stopping | ARST p=8 (ours, v3)     | MSE                     |     -5.073 |              8 |         8 |             40 |        40 |        0     |      -9.419 |       -2.169 |
| early stopping | ARST p=8 (ours, v3)     | FreDF-style             |     -1.119 |              8 |         8 |             39 |        40 |        0     |      -1.655 |       -0.531 |
| early stopping | ARST p=8 (ours, v3)     | WST (ours, v1)          |      0.059 |              4 |         8 |             15 |        40 |        0.132 |      -0.496 |        0.429 |
| early stopping | ARST p=8 (ours, v3)     | Spectral-WST (ours, v2) |      0.627 |              4 |         8 |             17 |        40 |        0.051 |      -0.734 |        2.552 |
| early stopping | AR-Gauss p=8            | MSE                     |     -2.032 |              7 |         8 |             21 |        24 |        0.002 |      -4.652 |        1.73  |
| early stopping | AR-Gauss p=8            | FreDF-style             |      2.443 |              3 |         8 |              6 |        24 |        0.001 |      -0.762 |       12.236 |
| early stopping | AR-Gauss p=8            | WST (ours, v1)          |      3.597 |              1 |         8 |              1 |        24 |        0     |      -0.009 |       13.976 |
| early stopping | AR-Gauss p=8            | Spectral-WST (ours, v2) |      4.218 |              1 |         8 |              3 |        24 |        0     |      -0.005 |       14.732 |
| early stopping | ARST p=2                | MSE                     |     -5.413 |              8 |         8 |             40 |        40 |        0     |     -10.361 |       -2.023 |
| early stopping | ARST p=2                | FreDF-style             |     -1.484 |              8 |         8 |             39 |        40 |        0     |      -2.773 |       -0.382 |
| early stopping | ARST p=2                | WST (ours, v1)          |     -0.312 |              4 |         8 |             23 |        40 |        0.017 |      -1.31  |        0.538 |
| early stopping | ARST p=2                | Spectral-WST (ours, v2) |      0.248 |              5 |         8 |             21 |        40 |        0.656 |      -0.472 |        1.675 |
| early stopping | ARST p=4                | MSE                     |     -5.427 |              8 |         8 |             24 |        24 |        0     |     -11.003 |       -2.079 |
| early stopping | ARST p=4                | FreDF-style             |     -1.222 |              8 |         8 |             23 |        24 |        0     |      -2.456 |       -0.341 |
| early stopping | ARST p=4                | WST (ours, v1)          |     -0.125 |              4 |         8 |             15 |        24 |        0.456 |      -0.968 |        0.437 |
| early stopping | ARST p=4                | Spectral-WST (ours, v2) |      0.471 |              2 |         8 |              7 |        24 |        0.121 |      -0.592 |        2.216 |
| early stopping | ARST p=16               | MSE                     |     -5.024 |              8 |         8 |             24 |        24 |        0     |      -9.877 |       -2.163 |
| early stopping | ARST p=16               | FreDF-style             |     -0.785 |              8 |         8 |             21 |        24 |        0     |      -1.27  |       -0.426 |
| early stopping | ARST p=16               | WST (ours, v1)          |      0.32  |              2 |         8 |              7 |        24 |        0.001 |      -0.079 |        1.031 |
| early stopping | ARST p=16               | Spectral-WST (ours, v2) |      0.923 |              2 |         8 |              9 |        24 |        0.014 |      -0.936 |        2.997 |
| early stopping | ARST p=8 + 30ep cosine  | MSE                     |     -5.374 |              8 |         8 |             24 |        24 |        0     |     -10.663 |       -2.286 |
| early stopping | ARST p=8 + 30ep cosine  | FreDF-style             |     -1.16  |              8 |         8 |             24 |        24 |        0     |      -2.042 |       -0.552 |
| early stopping | ARST p=8 + 30ep cosine  | WST (ours, v1)          |     -0.061 |              4 |         8 |             11 |        24 |        0.439 |      -0.544 |        0.246 |
| early stopping | ARST p=8 + 30ep cosine  | Spectral-WST (ours, v2) |      0.537 |              3 |         8 |              9 |        24 |        0.241 |      -0.728 |        2.279 |
| early stopping | Spectral-WST (ours, v2) | MSE                     |     -5.636 |              8 |         8 |             40 |        40 |        0     |     -10.122 |       -2.064 |
| early stopping | Spectral-WST (ours, v2) | FreDF-style             |     -1.719 |              8 |         8 |             38 |        40 |        0     |      -3.767 |       -0.248 |
| early stopping | Spectral-WST (ours, v2) | WST (ours, v1)          |     -0.548 |              4 |         8 |             25 |        40 |        0.162 |      -2.838 |        0.922 |
| last epoch     | ARST p=8 (ours, v3)     | WST (ours, v1)          |      0.028 |              4 |         8 |             20 |        40 |        0.265 |      -0.541 |        0.429 |
| last epoch     | ARST p=8 (ours, v3)     | Spectral-WST (ours, v2) |      0.616 |              2 |         8 |             12 |        40 |        0     |      -0.427 |        1.869 |
| last epoch     | AR-Gauss p=8            | WST (ours, v1)          |      4.255 |              0 |         8 |              1 |        24 |        0     |       0.015 |       13.976 |
| last epoch     | AR-Gauss p=8            | Spectral-WST (ours, v2) |      4.909 |              1 |         8 |              3 |        24 |        0     |      -0.39  |       14.661 |
| last epoch     | ARST p=2                | WST (ours, v1)          |     -0.332 |              4 |         8 |             22 |        40 |        0.032 |      -1.33  |        0.536 |
| last epoch     | ARST p=2                | Spectral-WST (ours, v2) |      0.25  |              4 |         8 |             21 |        40 |        0.037 |      -0.288 |        1.036 |
| last epoch     | ARST p=4                | WST (ours, v1)          |     -0.164 |              5 |         8 |             16 |        24 |        0.229 |      -0.956 |        0.379 |
| last epoch     | ARST p=4                | Spectral-WST (ours, v2) |      0.458 |              2 |         8 |              6 |        24 |        0.004 |      -0.274 |        1.58  |
| last epoch     | ARST p=16               | WST (ours, v1)          |      0.306 |              3 |         8 |              7 |        24 |        0.003 |      -0.042 |        1.031 |
| last epoch     | ARST p=16               | Spectral-WST (ours, v2) |      0.936 |              2 |         8 |              6 |        24 |        0.007 |      -0.55  |        2.527 |
| last epoch     | ARST p=8 + 30ep cosine  | WST (ours, v1)          |     -0.168 |              6 |         8 |             17 |        24 |        0.014 |      -0.814 |        0.246 |
| last epoch     | ARST p=8 + 30ep cosine  | Spectral-WST (ours, v2) |      0.456 |              2 |         8 |              6 |        24 |        0.107 |      -0.666 |        1.709 |
| last epoch     | Spectral-WST (ours, v2) | WST (ours, v1)          |     -0.576 |              6 |         8 |             29 |        40 |        0.038 |      -2.241 |        0.662 |

### Key methods with 5 seeds (n = 5 seeds per cell), early stopping

| setting | MSE | FreDF-style | WST (ours, v1) | Spectral-WST (ours, v2) | ARST p=2 | ARST p=8 (ours, v3) |
|---|---|---|---|---|---|---|
| clean · ETTh1 DLinear | 0.3901 | 0.3815 | **0.3771** | 0.3806 | 0.3791 | 0.3779 |
| clean · ETTh1 MLP | 0.3862 | 0.3798 | 0.3782 | 0.3782 | 0.3783 | **0.3778** |
| contam · ETTh1 DLinear | 0.3912 | 0.3823 | **0.3774** | 0.3808 | 0.3790 | 0.3780 |
| contam · ETTh1 MLP | 0.3906 | 0.3807 | 0.3781 | 0.3787 | 0.3784 | **0.3778** |
| clean · ETTh2 DLinear | 0.3211 | 0.2972 | 0.2911 | 0.2893 | **0.2889** | 0.2922 |
| clean · ETTh2 MLP | 0.3018 | 0.2906 | 0.2869 | **0.2797** | 0.2843 | 0.2868 |
| contam · ETTh2 DLinear | 0.3225 | 0.2960 | 0.2904 | 0.2894 | **0.2886** | 0.2917 |
| contam · ETTh2 MLP | 0.3039 | 0.2901 | 0.2880 | **0.2799** | 0.2843 | 0.2866 |

#### Paired comparisons on 5 seeds (40 seed-pairs)

| method                  | vs                      |   mean_pct |   cells_better |   n_cells |   seeds_better |   n_pairs |   wilcoxon_p |   best_cell |   worst_cell |
|:------------------------|:------------------------|-----------:|---------------:|----------:|---------------:|----------:|-------------:|------------:|-------------:|
| ARST p=2                | MSE                     |     -5.413 |              8 |         8 |             40 |        40 |        0     |     -10.361 |       -2.023 |
| ARST p=2                | FreDF-style             |     -1.484 |              8 |         8 |             39 |        40 |        0     |      -2.773 |       -0.382 |
| ARST p=2                | WST (ours, v1)          |     -0.312 |              4 |         8 |             23 |        40 |        0.017 |      -1.31  |        0.538 |
| ARST p=2                | Spectral-WST (ours, v2) |      0.248 |              5 |         8 |             21 |        40 |        0.656 |      -0.472 |        1.675 |
| ARST p=8 (ours, v3)     | MSE                     |     -5.073 |              8 |         8 |             40 |        40 |        0     |      -9.419 |       -2.169 |
| ARST p=8 (ours, v3)     | FreDF-style             |     -1.119 |              8 |         8 |             39 |        40 |        0     |      -1.655 |       -0.531 |
| ARST p=8 (ours, v3)     | WST (ours, v1)          |      0.059 |              4 |         8 |             15 |        40 |        0.132 |      -0.496 |        0.429 |
| ARST p=8 (ours, v3)     | Spectral-WST (ours, v2) |      0.627 |              4 |         8 |             17 |        40 |        0.051 |      -0.734 |        2.552 |
| Spectral-WST (ours, v2) | MSE                     |     -5.636 |              8 |         8 |             40 |        40 |        0     |     -10.122 |       -2.064 |
| Spectral-WST (ours, v2) | FreDF-style             |     -1.719 |              8 |         8 |             38 |        40 |        0     |      -3.767 |       -0.248 |
| Spectral-WST (ours, v2) | WST (ours, v1)          |     -0.548 |              4 |         8 |             25 |        40 |        0.162 |      -2.838 |        0.922 |
| WST (ours, v1)          | MSE                     |     -5.126 |              8 |         8 |             40 |        40 |        0     |      -9.808 |       -2.067 |
| WST (ours, v1)          | FreDF-style             |     -1.177 |              8 |         8 |             38 |        40 |        0     |      -2.015 |       -0.427 |
| WST (ours, v1)          | Spectral-WST (ours, v2) |      0.57  |              4 |         8 |             15 |        40 |        0.162 |      -0.914 |        2.921 |
