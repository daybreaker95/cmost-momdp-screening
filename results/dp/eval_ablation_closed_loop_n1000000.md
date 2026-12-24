# Closed-loop ablation (lambda = 0.001561, cap 600; engine, n = 1,000,000 paired, evaluation persons)

## Supplementary Table S16

| abstraction | prediction error (pp) | colos/person | CRC deaths/100k | delta vs frontier (mean +- SE) | regret at fixed lambda (mean +- SE) | forecast error |
|---|---|---|---|---|---|---|
| 11 states, memory, 6 classes (proposed, re-estimated) | 2.44 | 2.383 | 885.1 | +0.1 +- 9.8 | (reference) | -46 |
| Polyp stages pooled | 1.28 | 2.124 | 924.6 | +0.1 +- 12.0 | -1.0 +- 14.5 | -41 |
| No (tau, last finding) memory | 7.71 | 2.069 | 930.9 | -2.8 +- 9.4 | -3.3 +- 9.3 | -106 |
| Pooled stages and no memory | 8.73 | 2.056 | 913.2 | -22.8 +- 12.2 | -23.0 +- 12.1 | +89 |
| 3 risk classes | 2.79 | 2.427 | 886.4 | +7.0 +- 9.1 | +8.1 +- 8.8 | -69 |
| 1 risk class | 3.11 | 2.458 | 904.0 | +28.6 +- 10.5 | +30.5 +- 9.3 | -98 |

Frontier policies on the same persons (cap 600): lambda = 0.003534, 1.081 colonoscopies, 1190.7 deaths; lambda = 0.002691, 1.809 colonoscopies, 977.3 deaths; lambda = 0.00205, 1.961 colonoscopies, 951.9 deaths; lambda = 0.001561, 2.280 colonoscopies, 898.4 deaths; lambda = 0.001189, 2.874 colonoscopies, 821.6 deaths; lambda = 0.000905, 3.723 colonoscopies, 742.8 deaths

Interpolation brackets: full: c6b_death_lam0.001561 / c6b_death_lam0.001189 (w = 0.174, frontier 885.0); pooled: c6b_death_lam0.00205 / c6b_death_lam0.001561 (w = 0.512, frontier 924.5); nomem: c6b_death_lam0.00205 / c6b_death_lam0.001561 (w = 0.339, frontier 933.7); pooled_nomem: c6b_death_lam0.00205 / c6b_death_lam0.001561 (w = 0.298, frontier 936.0); c3: c6b_death_lam0.001561 / c6b_death_lam0.001189 (w = 0.248, frontier 879.4); c1: c6b_death_lam0.001561 / c6b_death_lam0.001189 (w = 0.299, frontier 875.4)

## Contrasts (chunk-paired mean +- SE)

| abstraction | d deaths vs q10y | d colos vs q10y | d deaths vs headline | d colos vs headline | d deaths vs full | d colos vs full | delta-frontier minus full |
|---|---|---|---|---|---|---|---|
| full | -142.5 +- 11.0 | -0.191 +- 0.001 | -14.3 +- 13.1 | +0.096 +- 0.002 | - | - | - |
| pooled | -103.0 +- 12.8 | -0.450 +- 0.001 | +25.2 +- 12.9 | -0.163 +- 0.001 | +39.5 +- 14.5 | -0.259 +- 0.001 | +0.0 +- 14.9 |
| nomem | -96.7 +- 10.1 | -0.505 +- 0.001 | +31.5 +- 14.1 | -0.218 +- 0.001 | +45.8 +- 9.3 | -0.314 +- 0.001 | -2.9 +- 11.6 |
| pooled_nomem | -114.4 +- 12.2 | -0.519 +- 0.002 | +13.8 +- 11.2 | -0.232 +- 0.001 | +28.1 +- 12.0 | -0.327 +- 0.001 | -22.8 +- 14.8 |
| c3 | -141.2 +- 10.0 | -0.147 +- 0.001 | -13.0 +- 12.2 | +0.140 +- 0.002 | +1.3 +- 8.8 | +0.044 +- 0.001 | +7.0 +- 8.9 |
| c1 | -123.6 +- 10.8 | -0.117 +- 0.001 | +4.6 +- 11.1 | +0.170 +- 0.001 | +18.9 +- 9.2 | +0.074 +- 0.001 | +28.5 +- 9.7 |

## Forecasts (per 100,000 alive and undiagnosed at the age-40 decision; model pooled 50/50 by sex)

| policy | model deaths | engine deaths (SE) | error | error % | model colos | engine colos |
|---|---|---|---|---|---|---|
| full | 861.4 | 907.3 (6.8) | -45.9 | -5.1% | 2.466 | 2.470 |
| pooled | 907.7 | 949.1 (11.0) | -41.4 | -4.4% | 2.194 | 2.201 |
| nomem | 850.1 | 955.7 (9.7) | -105.5 | -11.0% | 2.122 | 2.144 |
| pooled_nomem | 1025.2 | 936.7 (11.0) | +88.5 | +9.5% | 2.107 | 2.130 |
| c3 | 840.2 | 908.8 (8.2) | -68.6 | -7.6% | 2.477 | 2.515 |
| c1 | 828.8 | 926.6 (8.2) | -97.8 | -10.6% | 2.462 | 2.546 |
| dp_death_lam0.001561_q10y | 880.5 | 922.5 (10.0) | -42.0 | -4.6% | 2.369 | 2.370 |
| none | 1934.5 | 1945.6 (15.5) | -11.1 | -0.6% | 0.000 | 0.000 |
| q10y | 1040.5 | 1055.2 (8.5) | -14.7 | -1.4% | 2.664 | 2.668 |
| q5y | 750.0 | 808.4 (9.9) | -58.4 | -7.2% | 5.153 | 5.164 |

## Table 1B (reductions vs no screening, %; engine on the snapshot population, n = 965,098)

| model | 10-yearly death reduction | 10-yearly incidence reduction | 5-yearly death reduction | 5-yearly incidence reduction | MAE (pp) | max error (pp) |
|---|---|---|---|---|---|---|
| Engine (truth) | 45.8 | 41.6 | 58.4 | 51.8 | | |
| 11 states, memory, 6 classes (proposed, re-estimated) | 47.1 | 42.9 | 62.2 | 55.2 | 2.44 | 3.72 |
| Polyp stages pooled | 46.8 | 42.6 | 60.3 | 53.0 | 1.28 | 1.81 |
| No (tau, last finding) memory | 54.6 | 50.7 | 65.1 | 58.1 | 7.71 | 9.10 |
| Pooled stages and no memory | 37.7 | 31.6 | 51.8 | 41.7 | 8.73 | 10.17 |
| 3 risk classes | 46.4 | 42.3 | 63.5 | 56.6 | 2.79 | 5.01 |
| 1 risk class | 46.0 | 41.9 | 64.5 | 57.6 | 3.11 | 6.07 |

Engine snapshot rates: none 1945.6 deaths / 4643.1 dx, q10y 1055.2 deaths / 2713.3 dx, q5y 808.4 deaths / 2236.7 dx

Re-estimated proposed abstraction vs deployed kernels (in-model CRC deaths, rel. diff): none +0.05%, q10y -1.53%, q5y -2.36%

## Table 4 row (5 ablated variants)

colos 2.06--2.46; deaths 886--931; d deaths vs headline -13.0 to +31.5 (d colos -0.23 to +0.17); headline 2.288 / 899.4

## Prose quantities

- deaths_fewer_than_q10y_range: [96.69999999999997, 142.5]
- colos_fewer_than_q10y_all_positive: true
- memoryless_minus_full_colos: {"nomem": -0.31424799999999997, "pooled_nomem": -0.32748900000000003}
- memoryless_minus_full_deaths: {"nomem": 45.79999999999998, "pooled_nomem": 28.099999999999955}
- memoryless_regret: {"nomem": {"mean": -3.2541128000000072, "se_chunk": 9.30065365806701, "n_chunks": 20, "ci95_t": [-22.720604628054463, 16.212379028054446], "t": -0.34988001054931467, "p_two_sided": 0.730277218301101, "se_person": 12.632232221253073, "n_persons": 1000000}, "pooled_nomem": {"mean": -23.02103290000006, "se_chunk": 12.080431918197155, "n_chunks": 20, "ci95_t": [-48.30566749242806, 2.2636016924279403], "t": -1.9056465079963503, "p_two_sided": 0.07194129785339948, "se_person": 12.100907060631904, "n_persons": 1000000}}
- max_abs_delta_frontier: 28.571216540707248
- delta_frontier_range: [-22.76157700256779, 28.571216540707248]
- delta_frontier_range_five_ablated: [-22.76157700256779, 28.571216540707248]
- class_variants_minus_full_delta: {"c1": 28.50470742865809, "c3": 6.966126431261544}
- class_variants_minus_full_delta_paired: {"c1": {"mean": 28.504707428658072, "se_chunk": 9.744787692486991, "n_chunks": 20, "ci95_t": [8.10863238318121, 48.900782474134935], "t": 2.9251234945461717, "p_two_sided": 0.008685232634931098, "se_person": 12.016461282804038, "n_persons": 1000000}, "c3": {"mean": 6.966126431261517, "se_chunk": 8.941209963002269, "n_chunks": 20, "ci95_t": [-11.748041096817047, 25.680293959340084], "t": 0.779103327187995, "p_two_sided": 0.44551499024010677, "se_person": 11.859083898930441, "n_persons": 1000000}}
- ordering_by_prediction_error: ["pooled", "full", "c3", "c1", "nomem", "pooled_nomem"]
- ordering_by_delta_frontier: ["pooled_nomem", "nomem", "full", "pooled", "c3", "c1"]
- spearman_prediction_error_vs_delta: -0.48571428571428577
- forecast_error_death: {"full": -45.863225416427326, "pooled": -41.405576335878436, "nomem": -105.53082611099683, "pooled_nomem": 88.5191569136972, "c3": -68.63377538018358, "c1": -97.814613827215}
- forecast_error_death_pct: {"full": -5.055105884301414, "pooled": -4.362493330851924, "nomem": -11.042783174462844, "pooled_nomem": 9.450183772023824, "c3": -7.551968914817508, "c1": -10.555818872349043}
- headline_forecast: {"model": 880.4876827179675, "engine": 922.4969899429901, "optimism_pct": 4.553869300713798}
- q10y_forecast_error_pct: -1.395884517936874

## Figure S4 rows (name, prediction error, delta vs frontier, SE, forecast error)

- ['proposed', 2.44, 0.1, 9.8, -46]
- ['pooled stages', 1.28, 0.1, 12.0, -41]
- ['no memory', 7.71, -2.8, 9.4, -106]
- ['pooled + no memory', 8.73, -22.8, 12.2, 89]
- ['3 classes', 2.79, 7.0, 9.1, -69]
- ['1 class', 3.11, 28.6, 10.5, -98]
