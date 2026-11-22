
### ETTh1 DLinear (clean)

| loss | n | test MSE | test MAE | best val MSE | Δ test vs MSE (%) | seeds better | s/epoch |
|---|---|---|---|---|---|---|---|
| MSE (DF) | 5 | 0.3901 ± 0.0029 | 0.4051 ± 0.0046 | 0.6526 | – | – | 0.33 |
| FreDF-style | 5 | 0.3815 ± 0.0012 | 0.3953 ± 0.0018 | 0.6634 | -2.20 | 5/5 | 0.45 |
| Time-o1-style | 5 | 0.3826 ± 0.0006 | 0.3963 ± 0.0011 | 0.6644 | -1.92 | 5/5 | 0.36 |
| DistDF-style | 5 | 0.3906 ± 0.0029 | 0.4051 ± 0.0045 | 0.6521 | +0.13 | 0/5 | 1.75 |
| WG-Loss (ours, Gaussian) | 5 | 0.3779 ± 0.0007 | 0.3920 ± 0.0007 | 0.6733 | -3.12 | 5/5 | 0.84 |
| WST-Loss (ours, Student-t) | 5 | 0.3771 ± 0.0001 | 0.3897 ± 0.0001 | 0.6723 | -3.34 | 5/5 | 0.92 |

### ETTh1 MLP (clean)

| loss | n | test MSE | test MAE | best val MSE | Δ test vs MSE (%) | seeds better | s/epoch |
|---|---|---|---|---|---|---|---|
| MSE (DF) | 5 | 0.3862 ± 0.0039 | 0.4006 ± 0.0016 | 0.6977 | – | – | 0.61 |
| FreDF-style | 5 | 0.3798 ± 0.0018 | 0.3952 ± 0.0004 | 0.6950 | -1.65 | 5/5 | 0.67 |
| Time-o1-style | 5 | 0.3827 ± 0.0032 | 0.3985 ± 0.0015 | 0.6984 | -0.91 | 4/5 | 0.68 |
| DistDF-style | 5 | 0.3883 ± 0.0035 | 0.4020 ± 0.0017 | 0.6991 | +0.54 | 0/5 | 1.99 |
| WG-Loss (ours, Gaussian) | 5 | 0.3774 ± 0.0004 | 0.3911 ± 0.0002 | 0.7046 | -2.27 | 5/5 | 1.09 |
| WST-Loss (ours, Student-t) | 5 | 0.3782 ± 0.0003 | 0.3914 ± 0.0001 | 0.6928 | -2.07 | 5/5 | 1.24 |

### ETTh2 DLinear (clean)

| loss | n | test MSE | test MAE | best val MSE | Δ test vs MSE (%) | seeds better | s/epoch |
|---|---|---|---|---|---|---|---|
| MSE (DF) | 5 | 0.3211 ± 0.0246 | 0.3753 ± 0.0191 | 0.2257 | – | – | 0.34 |
| FreDF-style | 5 | 0.2972 ± 0.0056 | 0.3540 ± 0.0074 | 0.2140 | -7.45 | 5/5 | 0.43 |
| Time-o1-style | 5 | 0.2967 ± 0.0030 | 0.3532 ± 0.0034 | 0.2135 | -7.60 | 5/5 | 0.32 |
| DistDF-style | 5 | 0.3182 ± 0.0230 | 0.3727 ± 0.0182 | 0.2240 | -0.93 | 5/5 | 1.68 |
| WG-Loss (ours, Gaussian) | 5 | 0.3550 ± 0.0092 | 0.4023 ± 0.0067 | 0.2457 | +10.56 | 1/5 | 0.95 |
| WST-Loss (ours, Student-t) | 5 | 0.2911 ± 0.0001 | 0.3412 ± 0.0003 | 0.2137 | -9.34 | 5/5 | 0.92 |

### ETTh2 MLP (clean)

| loss | n | test MSE | test MAE | best val MSE | Δ test vs MSE (%) | seeds better | s/epoch |
|---|---|---|---|---|---|---|---|
| MSE (DF) | 5 | 0.3018 ± 0.0029 | 0.3502 ± 0.0024 | 0.2168 | – | – | 0.65 |
| FreDF-style | 5 | 0.2906 ± 0.0023 | 0.3403 ± 0.0012 | 0.2088 | -3.69 | 5/5 | 0.74 |
| Time-o1-style | 5 | 0.2933 ± 0.0022 | 0.3427 ± 0.0010 | 0.2112 | -2.81 | 5/5 | 0.75 |
| DistDF-style | 5 | 0.3034 ± 0.0027 | 0.3514 ± 0.0022 | 0.2177 | +0.53 | 0/5 | 2.02 |
| WG-Loss (ours, Gaussian) | 5 | 0.2916 ± 0.0007 | 0.3391 ± 0.0007 | 0.2124 | -3.37 | 5/5 | 1.30 |
| WST-Loss (ours, Student-t) | 5 | 0.2869 ± 0.0005 | 0.3334 ± 0.0004 | 0.2085 | -4.93 | 5/5 | 1.28 |

### ETTh1 DLinear (contam)

| loss | n | test MSE | test MAE | best val MSE | Δ test vs MSE (%) | seeds better | s/epoch |
|---|---|---|---|---|---|---|---|
| MSE (DF) | 5 | 0.3912 ± 0.0012 | 0.4055 ± 0.0019 | 0.6584 | – | – | 0.35 |
| FreDF-style | 5 | 0.3823 ± 0.0011 | 0.3962 ± 0.0018 | 0.6634 | -2.27 | 5/5 | 0.39 |
| Time-o1-style | 5 | 0.3850 ± 0.0010 | 0.3990 ± 0.0014 | 0.6653 | -1.59 | 5/5 | 0.33 |
| DistDF-style | 5 | 0.3920 ± 0.0011 | 0.4055 ± 0.0017 | 0.6583 | +0.21 | 0/5 | 1.83 |
| WG-Loss (ours, Gaussian) | 5 | 0.3852 ± 0.0006 | 0.3993 ± 0.0008 | 0.6689 | -1.53 | 5/5 | 1.01 |
| WST-Loss (ours, Student-t) | 5 | 0.3774 ± 0.0001 | 0.3901 ± 0.0002 | 0.6723 | -3.52 | 5/5 | 1.05 |

### ETTh1 MLP (contam)

| loss | n | test MSE | test MAE | best val MSE | Δ test vs MSE (%) | seeds better | s/epoch |
|---|---|---|---|---|---|---|---|
| MSE (DF) | 5 | 0.3906 ± 0.0010 | 0.4041 ± 0.0013 | 0.7017 | – | – | 0.61 |
| FreDF-style | 5 | 0.3807 ± 0.0013 | 0.3958 ± 0.0009 | 0.6964 | -2.52 | 5/5 | 0.66 |
| Time-o1-style | 5 | 0.3857 ± 0.0026 | 0.4004 ± 0.0012 | 0.7013 | -1.24 | 5/5 | 0.61 |
| DistDF-style | 5 | 0.3944 ± 0.0021 | 0.4069 ± 0.0020 | 0.7052 | +0.98 | 0/5 | 2.00 |
| WG-Loss (ours, Gaussian) | 5 | 0.3860 ± 0.0015 | 0.3993 ± 0.0009 | 0.7048 | -1.18 | 5/5 | 1.10 |
| WST-Loss (ours, Student-t) | 5 | 0.3781 ± 0.0004 | 0.3916 ± 0.0002 | 0.6919 | -3.18 | 5/5 | 0.98 |

### ETTh2 DLinear (contam)

| loss | n | test MSE | test MAE | best val MSE | Δ test vs MSE (%) | seeds better | s/epoch |
|---|---|---|---|---|---|---|---|
| MSE (DF) | 5 | 0.3225 ± 0.0142 | 0.3771 ± 0.0111 | 0.2272 | – | – | 0.37 |
| FreDF-style | 5 | 0.2960 ± 0.0029 | 0.3523 ± 0.0037 | 0.2132 | -8.22 | 5/5 | 0.41 |
| Time-o1-style | 5 | 0.2989 ± 0.0036 | 0.3552 ± 0.0039 | 0.2149 | -7.31 | 5/5 | 0.35 |
| DistDF-style | 5 | 0.3209 ± 0.0136 | 0.3756 ± 0.0106 | 0.2261 | -0.49 | 4/5 | 1.86 |
| WG-Loss (ours, Gaussian) | 5 | 0.3197 ± 0.0014 | 0.3742 ± 0.0012 | 0.2245 | -0.85 | 2/5 | 0.82 |
| WST-Loss (ours, Student-t) | 5 | 0.2904 ± 0.0001 | 0.3386 ± 0.0004 | 0.2122 | -9.94 | 5/5 | 0.97 |

### ETTh2 MLP (contam)

| loss | n | test MSE | test MAE | best val MSE | Δ test vs MSE (%) | seeds better | s/epoch |
|---|---|---|---|---|---|---|---|
| MSE (DF) | 5 | 0.3039 ± 0.0034 | 0.3520 ± 0.0022 | 0.2181 | – | – | 0.65 |
| FreDF-style | 5 | 0.2901 ± 0.0025 | 0.3400 ± 0.0012 | 0.2092 | -4.56 | 5/5 | 0.72 |
| Time-o1-style | 5 | 0.2941 ± 0.0024 | 0.3435 ± 0.0012 | 0.2118 | -3.25 | 5/5 | 0.65 |
| DistDF-style | 5 | 0.3064 ± 0.0027 | 0.3541 ± 0.0018 | 0.2199 | +0.82 | 0/5 | 2.01 |
| WG-Loss (ours, Gaussian) | 5 | 0.2943 ± 0.0010 | 0.3423 ± 0.0007 | 0.2116 | -3.17 | 5/5 | 1.20 |
| WST-Loss (ours, Student-t) | 5 | 0.2880 ± 0.0004 | 0.3337 ± 0.0001 | 0.2083 | -5.23 | 5/5 | 1.37 |

### Ablation of the covariance structure (Student-t NLL, clean labels)

| dataset | model | loss | n | test MSE | best val MSE |
|---|---|---|---|---|---|
| ETTh1 | DLinear | MSE | 5 | 0.3901 ± 0.0029 | 0.6526 |
| ETTh1 | DLinear | Student-t, full Σ (WST) | 5 | 0.3771 ± 0.0001 | 0.6723 |
| ETTh1 | DLinear | Student-t, diagonal Σ | 5 | 0.3814 ± 0.0018 | 0.6605 |
| ETTh1 | DLinear | Student-t, isotropic Σ=σ²I | 5 | 0.3811 ± 0.0019 | 0.6621 |
| ETTh1 | MLP | MSE | 5 | 0.3862 ± 0.0039 | 0.6977 |
| ETTh1 | MLP | Student-t, full Σ (WST) | 5 | 0.3782 ± 0.0003 | 0.6928 |
| ETTh1 | MLP | Student-t, diagonal Σ | 5 | 0.3869 ± 0.0037 | 0.7002 |
| ETTh1 | MLP | Student-t, isotropic Σ=σ²I | 5 | 0.3869 ± 0.0038 | 0.7012 |
| ETTh2 | DLinear | MSE | 5 | 0.3211 ± 0.0246 | 0.2257 |
| ETTh2 | DLinear | Student-t, full Σ (WST) | 5 | 0.2911 ± 0.0001 | 0.2137 |
| ETTh2 | DLinear | Student-t, diagonal Σ | 5 | 0.2955 ± 0.0003 | 0.2092 |
| ETTh2 | DLinear | Student-t, isotropic Σ=σ²I | 5 | 0.2953 ± 0.0007 | 0.2091 |
| ETTh2 | MLP | MSE | 5 | 0.3018 ± 0.0029 | 0.2168 |
| ETTh2 | MLP | Student-t, full Σ (WST) | 5 | 0.2869 ± 0.0005 | 0.2085 |
| ETTh2 | MLP | Student-t, diagonal Σ | 5 | 0.2852 ± 0.0015 | 0.2151 |
| ETTh2 | MLP | Student-t, isotropic Σ=σ²I | 5 | 0.2851 ± 0.0016 | 0.2167 |

### Residual correlation diagnostics (seed 0, DLinear, clean)

| dataset   | loss   |   mean_abs_offdiag_corr_residual |   mean_abs_offdiag_corr_whitened |
|:----------|:-------|---------------------------------:|---------------------------------:|
| ETTh1     | mse    |                         0.213027 |                      nan         |
| ETTh1     | fredf  |                         0.213633 |                      nan         |
| ETTh1     | timeo1 |                         0.211612 |                      nan         |
| ETTh1     | distdf |                         0.213703 |                      nan         |
| ETTh1     | wgauss |                         0.211339 |                        0.0209748 |
| ETTh1     | wst    |                         0.215174 |                        0.0196423 |
| ETTh2     | mse    |                         0.415481 |                      nan         |
| ETTh2     | fredf  |                         0.42547  |                      nan         |
| ETTh2     | timeo1 |                         0.425123 |                      nan         |
| ETTh2     | distdf |                         0.416116 |                      nan         |
| ETTh2     | wgauss |                         0.41941  |                        0.0232559 |
| ETTh2     | wst    |                         0.441994 |                        0.0221596 |
