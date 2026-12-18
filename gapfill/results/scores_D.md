# Gap-fill scores, set D (256 gaps)

## Table 2: errors averaged over gaps, coverage over hours

| variable | regression MAE | regression RMSE | DS mean MAE | DS mean RMSE | DS member MAE | coverage % |
|---|---|---|---|---|---|---|
| temperature | 0.676 | 0.968 | 0.648 | 0.902 | 0.843 | 76.8 |
| humidity | 3.848 | 5.338 | 3.689 | 5.099 | 4.781 | 75.1 |
| rain | 0.090 | 0.427 | 0.090 | 0.447 | 0.107 | 80.3 |
| pressure | 0.285 | 0.437 | 0.282 | 0.420 | 0.379 | 80.0 |
| wind | 0.763 | 1.040 | 0.740 | 1.003 | 0.954 | 77.3 |
| cloud | 1.416 | 2.062 | 1.278 | 1.988 | 1.435 | 77.0 |

## Figure 2a: MAE of DS / MAE of regression, 95 % interval

| variable | ensemble mean | single member |
|---|---|---|
| temperature | 0.96 [0.91, 1.01] | 1.25 [1.19, 1.31] |
| humidity | 0.96 [0.91, 1.01] | 1.24 [1.19, 1.30] |
| rain | 1.01 [0.92, 1.10] | 1.19 [1.09, 1.31] |
| pressure | 0.99 [0.93, 1.04] | 1.33 [1.26, 1.40] |
| wind | 0.97 [0.92, 1.02] | 1.25 [1.19, 1.31] |
| cloud | 0.90 [0.86, 0.94] | 1.01 [0.97, 1.06] |

## Figure 2b: filled / truth, 95 % interval

| check | DS | regression |
|---|---|---|
| hour-to-hour change | 1.05 [1.02, 1.08] | 0.69 [0.68, 0.71] |
| clear or overcast hours | 0.94 [0.90, 0.98] | 0.59 [0.53, 0.64] |
| heavy-rain hours | 0.78 [0.65, 0.94] | 0.83 [0.61, 1.07] |

## Consistency, 95 % interval

| check | truth | DS | DS, variables shuffled | regression |
|---|---|---|---|---|
| dewpoint change / truth | - | 1.09 [1.05, 1.14] | 1.47 [1.41, 1.55] | 0.60 [0.57, 0.63] |
| T - dewpoint in rain (K) | 1.53 [1.34, 1.74] | 1.83 [1.62, 2.05] | 2.05 [1.83, 2.30] | 2.32 [2.03, 2.63] |

Heavy-rain 99th percentile, DS members / truth: 0.73
