# Engine tables recomputed from results/dp/runs (20 chunks of 50 000 per arm, evaluation seeds)

## Table 2 / Supplementary Table S17 (all arms)

| arm | colos | CRC deaths /100k (SE) | CRC dx /100k (SE) | deaths averted /1000 colos | dx averted /1000 colos | comp deaths /100k (SE) | LY from 40 |
|---|---|---|---|---|---|---|---|
| none | 0.000 | 1887.0 (15.0) | 4556.3 (20.8) | nan | nan | 0.6 (0.2) | 37.405 |
| q10y | 2.574 | 1027.6 (8.5) | 2693.9 (15.4) | 3.34 | 7.23 | 8.1 (0.9) | 37.534 |
| bestfixed_q10y_54_64_74 | 2.443 | 981.3 (9.7) | 2616.6 (18.2) | 3.71 | 7.94 | 7.4 (0.8) | 37.527 |
| dp_death_lam0.001561_q10y | 2.288 | 899.4 (10.0) | 2511.0 (15.0) | 4.32 | 8.94 | 8.3 (0.7) | 37.505 |
| dp_inc_lam0.005125_q10y | 2.164 | 919.1 (12.0) | 2473.0 (19.8) | 4.47 | 9.63 | 7.2 (0.8) | 37.520 |
| rule_52_10_5_3_3 | 2.890 | 854.8 (9.5) | 2355.5 (17.5) | 3.57 | 7.62 | 9.2 (1.0) | 37.526 |
| q5y | 4.984 | 789.6 (9.8) | 2233.9 (12.4) | 2.20 | 4.66 | 15.9 (1.6) | 37.560 |
| bestfixed_q5y_48_54_60_66_72_78 | 4.880 | 721.6 (7.6) | 2131.8 (15.5) | 2.39 | 4.97 | 15.1 (1.2) | 37.555 |
| dp_death_lam0.00069_q5y | 4.581 | 681.4 (7.4) | 2048.1 (15.0) | 2.63 | 5.47 | 17.4 (1.4) | 37.547 |
| dp_inc_lam0.001724_q5y | 5.150 | 665.2 (7.6) | 1995.7 (13.8) | 2.37 | 4.97 | 17.8 (1.2) | 37.560 |
| dp_death_lam0.001561_obsclass | 1.663 | 842.7 (8.7) | 2312.6 (13.9) | 6.28 | 13.49 | 7.4 (1.0) | 37.523 |
| q10y_surv | 2.946 | 880.8 (9.7) | 2371.7 (16.8) | 3.42 | 7.41 | 10.1 (1.0) | 37.543 |
| dp_death_lam0.001189_surv | 2.875 | 817.2 (8.4) | 2300.0 (10.0) | 3.72 | 7.85 | 10.0 (0.7) | 37.523 |
| us_q10y | 3.361 | 879.9 (10.9) | 2415.1 (16.7) | 3.00 | 6.37 | 11.3 (1.3) | 37.528 |
| us_q10y_surv | 3.578 | 819.7 (10.3) | 2269.3 (18.7) | 2.98 | 6.39 | 14.5 (1.3) | 37.553 |
| us_q10y_surv_long | 3.479 | 824.4 (11.1) | 2280.2 (14.0) | 3.05 | 6.54 | 13.6 (0.7) | 37.538 |
| dp_death_lam0.00107_us | 3.280 | 766.1 (11.3) | 2236.7 (16.2) | 3.42 | 7.07 | 12.1 (1.0) | 37.534 |
| dp_death_lam0.00101_us | 3.655 | 748.7 (8.7) | 2189.9 (17.1) | 3.11 | 6.47 | 11.9 (0.9) | 37.528 |

## Table 3 (paired, mean +- chunk SE per 100,000; first nine rows)

| contrast | d colos | d deaths | d dx | d comp deaths | d LY /1000 |
|---|---|---|---|---|---|
| dp_death_lam0.001561_q10y - q10y | -0.287 | -128.2 +- 13.4 | -182.9 +- 14.6 | +0.2 +- 1.0 | -29.0 +- 12.3 |
| dp_death_lam0.001561_q10y - bestfixed_q10y_54_64_74 | -0.155 | -81.9 +- 14.1 | -105.6 +- 16.7 | +0.9 +- 1.0 | -22.2 +- 12.3 |
| dp_death_lam0.00069_q5y - q5y | -0.403 | -108.2 +- 11.9 | -185.8 +- 20.2 | +1.5 +- 1.9 | -13.2 +- 14.0 |
| dp_death_lam0.00069_q5y - bestfixed_q5y_48_54_60_66_72_78 | -0.298 | -40.2 +- 9.2 | -83.7 +- 16.0 | +2.3 +- 1.7 | -8.4 +- 15.3 |
| dp_death_lam0.001189_surv - q10y_surv | -0.072 | -63.6 +- 11.3 | -71.7 +- 11.8 | -0.1 +- 1.3 | -20.1 +- 15.5 |
| dp_death_lam0.001189_surv - us_q10y_surv | -0.703 | -2.5 +- 12.4 | +30.7 +- 19.6 | -4.5 +- 1.3 | -29.4 +- 19.4 |
| dp_death_lam0.00107_us - us_q10y_surv | -0.298 | -53.6 +- 12.4 | -32.6 +- 21.5 | -2.4 +- 1.5 | -18.6 +- 20.6 |
| dp_death_lam0.00101_us - us_q10y_surv | +0.077 | -71.0 +- 12.4 | -79.4 +- 25.7 | -2.6 +- 1.7 | -24.7 +- 20.1 |
| dp_death_lam0.001561_obsclass - q10y | -0.911 | -184.9 +- 9.6 | -381.3 +- 17.1 | -0.7 +- 1.4 | -10.4 +- 11.9 |

## Supplementary Table S11 (paired; chunk SE, t(19) 95 % CI, person-level SE, Holm-adjusted p for the death contrasts)

| contrast | d colos | d deaths: mean +- chunk SE [95 % CI] (person SE) | |d|/SE | p (Holm) | d dx: mean +- SE (person SE) | d comp deaths | d LY /1000 |
|---|---|---|---|---|---|---|---|
| dp_death_lam0.001561_q10y - q10y | -0.287 | -128.2 +- 13.4 [-156.1, -100.3] (13.2) | 9.6 | 1.0e-08 (5.0e-08) | -182.9 +- 14.6 (20.9) | +0.2 +- 1.0 | -29.0 +- 12.3 |
| dp_death_lam0.001561_q10y - bestfixed_q10y_54_64_74 | -0.155 | -81.9 +- 14.1 [-111.3, -52.5] (13.0) | 5.8 | 1.3e-05 (3.9e-05) | -105.6 +- 16.7 (20.6) | +0.9 +- 1.0 | -22.2 +- 12.3 |
| dp_death_lam0.00069_q5y - q5y | -0.403 | -108.2 +- 11.9 [-133.2, -83.2] (11.9) | 9.1 | 2.5e-08 (9.8e-08) | -185.8 +- 20.2 (19.8) | +1.5 +- 1.9 | -13.2 +- 14.0 |
| dp_death_lam0.00069_q5y - bestfixed_q5y_48_54_60_66_72_78 | -0.298 | -40.2 +- 9.2 [-59.4, -21.0] (11.7) | 4.4 | 3.2e-04 (6.4e-04) | -83.7 +- 16.0 (19.6) | +2.3 +- 1.7 | -8.4 +- 15.3 |
| dp_death_lam0.001561_obsclass - q10y | -0.911 | -184.9 +- 9.6 [-205.0, -164.8] (13.5) | 19.2 | 6.4e-14 (4.5e-13) | -381.3 +- 17.1 (21.4) | -0.7 +- 1.4 | -10.4 +- 11.9 |
| rule_52_10_5_3_3 - q10y | +0.315 | -172.8 +- 11.9 [-197.6, -148.0] (12.9) | 14.6 | 9.3e-12 (5.6e-11) | -338.4 +- 22.9 (20.4) | +1.1 +- 1.4 | -7.3 +- 12.2 |
| bestfixed_q10y_54_64_74 - q10y | -0.132 | -46.3 +- 12.5 [-72.4, -20.2] (13.4) | 3.7 | 1.5e-03 (1.5e-03) | -77.3 +- 24.1 (20.9) | -0.7 +- 1.2 | -6.8 +- 14.7 |
| dp_death_lam0.001561_q10y - q10y (comp, LY) | | | | | | +0.2 +- 1.0 | -29.0 +- 12.3 |
| dp_death_lam0.00069_q5y - q5y (comp, LY) | | | | | | +1.5 +- 1.9 | -13.2 +- 14.0 |

## Relative gain in events averted per colonoscopy (paired chunk bootstrap)

- dp_death_lam0.001561_q10y vs q10y: deaths +29.3% (95% CI 25.7 to 33.1), diagnoses +23.6% (95% CI 21.8 to 25.5); 20 chunks, 20000 resamples
- dp_death_lam0.00069_q5y vs q5y: deaths +19.5% (95% CI 17.3 to 21.9), diagnoses +17.5% (95% CI 15.7 to 19.3); 20 chunks, 20000 resamples
- dp_death_lam0.001561_q10y vs bestfixed_q10y_54_64_74: deaths +16.4% (95% CI 13.1 to 19.8), diagnoses +12.6% (95% CI 10.8 to 14.5); 20 chunks, 20000 resamples
- dp_death_lam0.00069_q5y vs bestfixed_q5y_48_54_60_66_72_78: deaths +10.2% (95% CI 8.7 to 11.9), diagnoses +10.2% (95% CI 8.8 to 11.5); 20 chunks, 20000 resamples

## Supplementary Table S5 (by true risk class; colos / deaths per 100k / dx per 100k)

| arm | low | mid | high |
|---|---|---|---|
| none | 0.00 / 710 / 1752 | 0.00 / 1992 / 4855 | 0.00 / 12716 / 29923 |
| q10y | 2.58 / 575 / 1568 | 2.57 / 1021 / 2684 | 2.48 / 5609 / 14049 |
| q5y | 5.00 / 520 / 1562 | 4.98 / 783 / 2215 | 4.82 / 3548 / 9127 |
| dp_death_lam0.001561_q10y | 1.97 / 596 / 1579 | 2.35 / 967 / 2769 | 4.92 / 3322 / 9510 |
| dp_death_lam0.001561_obsclass | 0.00 / 713 / 1746 | 2.86 / 861 / 2513 | 7.51 / 1976 / 6174 |

## Table 1A population definitions (engine; mask from the quarterly arm 'none_qr' (row 157 = start of Q2 of age 40), evaluation seeds)

| arm | mask | n | CRC deaths /100k | CRC dx /100k |
|---|---|---|---|---|
| none | snapshot_q2_age40 | 965,098 | 1945.6 | 4643.1 |
| none | death_year_ge41_and_undiagnosed_at_40 | 963,678 | 1945.0 | 4642.8 |
| q10y | snapshot_q2_age40 | 965,098 | 1055.2 | 2713.3 |
| q10y | death_year_ge41_and_undiagnosed_at_40 | 963,678 | 1053.0 | 2710.2 |
| q5y | snapshot_q2_age40 | 965,098 | 808.4 | 2236.7 |
| q5y | death_year_ge41_and_undiagnosed_at_40 | 963,678 | 805.8 | 2232.9 |

Model (exact): none: 1934.5 / 4641.5, q10y: 1040.5 / 2685.0, q5y: 750.0 / 2129.7

## Prose quantities

- colos_fewer_vs_q10y_pct: 11.15
- colos_fewer_vs_q5y_pct: 8.083
- colos_fewer_vs_bf10_pct: 6.353
- colos_fewer_vs_bf5_pct: 6.111
- mort_lower_vs_q10y_pct: 12.48
- inc_lower_vs_q10y_pct: 6.789
- mort_lower_vs_q5y_pct: 13.7
- inc_lower_vs_q5y_pct: 8.317
- eff_gain_vs_q10y_pct: 29.33
- effx_gain_vs_q10y_pct: 23.6
- eff_gain_vs_q5y_pct: 19.52
- effx_gain_vs_q5y_pct: 17.5
- bestfixed_share_of_adaptive_gain_pct: 36.12
- bestfixed_share_of_adaptive_gain_paired_pct: 36.12
- model_error_q5y_death_pct: -7.226
- model_error_q10y_death_pct: -1.396
- model_error_none_death_pct: -0.5716
- model_error_q5y_dx_pct: -4.784
- model_error_q10y_dx_pct: -1.044
- model_error_none_dx_pct: -0.03423
- engine_snapshot_death_reduction_q10y_pct: 45.76
- engine_snapshot_dx_reduction_q10y_pct: 41.56
- engine_snapshot_death_reduction_q5y_pct: 58.45
- engine_snapshot_dx_reduction_q5y_pct: 51.83
- model_error_none_death_vs_alive_undiagnosed_at_41_pct: -0.5431
- s11_person_se_death_min: 11.66
- s11_person_se_death_max: 13.47
- s11_adaptive_person_se_death_min: 11.66
- s11_adaptive_person_se_death_max: 13.47
- s11_adaptive_min_ratio_to_se: 4.38
- s11_adaptive_max_p_holm: 0.0006446
- comp_death_q10y: 8.1
- comp_death_adaptive_q10y: 8.3
- comp_death_q5y: 15.9
- comp_death_adaptive_q5y: 17.4
- q10y_surv_colos_more_than_adaptive_q10y_pct: 28.8
- dp_death_lam0.00107_us_colos_fewer_than_us_surv_pct: 8.331
- dp_death_lam0.001189_surv_colos_fewer_than_us_surv_pct: 19.65
