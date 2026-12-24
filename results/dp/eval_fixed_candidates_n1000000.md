# Top in-model fixed schedules re-evaluated in the engine (Supplementary Table S24; n = 1,000,000 per arm)

Evaluation seeds (disjoint from the estimation cohorts); chunk-paired mean +- SE (ddof 1) over 20 chunk pairs. Deaths and diagnoses per 100,000, life-years per 1000 from 40.
Selection reproduces the schedules, ranks and in-model deaths of Table S24: True.

## 10-yearly volume (adaptive dp_death_lam0.001561_q10y: 2.288 colonoscopies, 899.4 deaths; guideline 50/60/70: 2.574, 1027.6)

| in-model rank | ages | in-model deaths | in-model colos | engine colos | engine deaths (SE) | engine dx (SE) | engine LY/1000 | adaptive - fixed: d deaths | d colos | d dx | d LY/1000 | fixed - guideline: d deaths | d colos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 54/64/74 | 961.8 | 2.530 | 2.443 | 981.3 (9.7) | 2616.6 (18.2) | 37527.0 | -81.9 +- 14.1 | -0.155 | -105.6 +- 16.7 | -22.2 +- 12.3 | -46.3 +- 12.5 | -0.132 |
| 2 | 54/65/76 | 963.6 | 2.471 | 2.387 | 967.5 (10.4) | 2634.1 (16.9) | 37530.6 | -68.1 +- 14.3 | -0.100 | -123.1 +- 21.6 | -25.8 +- 15.0 | -60.1 +- 12.0 | -0.187 |
| 3 | 54/64/76 | 963.7 | 2.483 | 2.398 | 966.9 (9.1) | 2609.3 (14.3) | 37523.5 | -67.5 +- 12.9 | -0.111 | -98.3 +- 17.0 | -18.7 +- 12.5 | -60.7 +- 12.6 | -0.176 |
| 4 (engine-best) | 54/66/76 | 966.2 | 2.458 | 2.374 | 962.7 (8.7) | 2632.6 (18.1) | 37514.9 | -63.3 +- 12.7 | -0.086 | -121.6 +- 18.5 | -10.1 +- 12.0 | -64.9 +- 12.2 | -0.200 |
| 5 | 54/66/74 | 966.4 | 2.504 | 2.418 | 969.8 (9.2) | 2619.5 (17.1) | 37518.8 | -70.4 +- 14.2 | -0.131 | -108.5 +- 19.5 | -14.0 +- 10.5 | -57.8 +- 11.8 | -0.156 |
| 6 | 58/67/76 | 969.3 | 2.419 | 2.334 | 979.5 (9.4) | 2683.1 (16.0) | 37514.6 | -80.1 +- 8.6 | -0.047 | -172.1 +- 14.2 | -9.8 +- 10.3 | -48.1 +- 10.7 | -0.240 |
| 7 | 58/68/76 | 969.5 | 2.403 | 2.320 | 982.5 (10.5) | 2689.3 (17.2) | 37502.5 | -83.1 +- 13.4 | -0.032 | -178.3 +- 18.4 | +2.3 +- 10.2 | -45.1 +- 14.0 | -0.255 |
| 8 | 58/68/78 | 970.7 | 2.352 | 2.271 | 971.1 (9.1) | 2695.8 (15.5) | 37502.3 | -71.7 +- 10.6 | +0.017 | -184.8 +- 16.7 | +2.5 +- 8.8 | -56.5 +- 10.3 | -0.304 |

Adaptive - every candidate (deaths): -83.1 to -63.3; engine-best candidate 54/66/76 (in-model rank 4).
Adaptive - guideline (deaths): -128.2 +- 13.4.
Share captured by re-optimising fixed ages: model's choice -46.3 +- 12.5 of -128.2 = 36%; engine-best -64.9 +- 12.2 = 51%.

## 5-yearly volume (adaptive dp_death_lam0.00069_q5y: 4.581 colonoscopies, 681.4 deaths; guideline 50/55/60/65/70/75: 4.984, 789.6)

| in-model rank | ages | in-model deaths | in-model colos | engine colos | engine deaths (SE) | engine dx (SE) | engine LY/1000 | adaptive - fixed: d deaths | d colos | d dx | d LY/1000 | fixed - guideline: d deaths | d colos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 48/54/60/66/72/78 | 697.0 | 5.049 | 4.880 | 721.6 (7.6) | 2131.8 (15.5) | 37555.1 | -40.2 +- 9.2 | -0.298 | -83.7 +- 16.0 | -8.4 +- 15.3 | -68.0 +- 12.9 | -0.105 |
| 2 (engine-best) | 45/52/59/66/73/80 | 698.3 | 5.004 | 4.833 | 699.7 (10.1) | 2118.9 (14.8) | 37527.9 | -18.3 +- 13.2 | -0.251 | -70.8 +- 19.3 | +18.8 +- 12.4 | -89.9 +- 10.5 | -0.151 |
| 3 | 50/56/62/68/74/80 | 706.3 | 4.886 | 4.721 | 723.7 (7.3) | 2178.4 (12.8) | 37544.8 | -42.3 +- 9.7 | -0.139 | -130.3 +- 11.1 | +1.9 +- 9.0 | -65.9 +- 10.6 | -0.263 |
| 4 | 49/55/61/67/73/79 | 710.6 | 4.972 | 4.801 | 724.5 (10.2) | 2140.3 (16.7) | 37533.0 | -43.1 +- 11.7 | -0.220 | -92.2 +- 17.5 | +13.7 +- 13.1 | -65.1 +- 12.0 | -0.183 |
| 5 | 47/53/59/65/71/77 | 716.4 | 5.125 | 4.950 | 764.5 (6.4) | 2153.6 (19.2) | 37541.2 | -83.1 +- 9.7 | -0.369 | -105.5 +- 20.3 | +5.4 +- 15.5 | -25.1 +- 12.7 | -0.034 |

Adaptive - every candidate (deaths): -83.1 to -18.3; engine-best candidate 45/52/59/66/73/80 (in-model rank 2).
Adaptive - guideline (deaths): -108.2 +- 11.9.
Share captured by re-optimising fixed ages: model's choice -68.0 +- 12.9 of -108.2 = 63%; engine-best -89.9 +- 10.5 = 83%.

