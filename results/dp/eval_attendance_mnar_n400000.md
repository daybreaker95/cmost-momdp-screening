# Attendance that depends on latent risk (Supplementary Table S19), n = 400,000 per arm

Evaluation seeds; 8 chunk pairs. Top 20 %: individual_risk > 3.618164 (0.8 quantile of the CMOST13 individual-risk pool); realised share 19.90 %. Cells: colonoscopies per person / CRC deaths per 100,000. Contrasts: chunk-paired mean +- SE per 100,000 (person-level SE in brackets).

| Arm | MCAR 0.72 | MNAR 0.4/0.8 | Strong MNAR 0.2/0.8 | Top 20 % risk, Strong MNAR 0.2/0.8 |
|---|---|---|---|---|
| 10-yearly, missed slot lost | 1.85 / 1191 | 1.86 / 1350 | 1.76 / 1452 | 0.50 / 4319 |
| 10-yearly + annual recall | 2.56 / 1008 | 2.56 / 1038 | 2.50 / 1042 | 2.19 / 2408 |
| Best fixed 54/64/74 + annual recall | 2.43 / 962 | 2.42 / 975 | 2.35 / 1036 | 1.98 / 2451 |
| Adaptive, lambda = 0.001561 (unchanged) | 2.14 / 940 | 2.08 / 952 | 1.95 / 1058 | 1.77 / 2460 |
| Adaptive, lambda = 0.001189 (unchanged) | 2.69 / 847 | 2.61 / 890 | 2.45 / 1002 | 2.06 / 2340 |
| Delta deaths: dp_lam0.001561 - bestfixed_54_64_74_recall | -21.2 +- 13.7 [20.6] | -23.0 +- 14.1 [20.7] | +21.5 +- 23.3 [21.6] | +8.7 +- 64.3 [72.2] |
| Delta deaths: dp_lam0.001189 - bestfixed_54_64_74_recall | -115.0 +- 18.6 [20.1] | -84.5 +- 24.2 [20.4] | -34.5 +- 20.2 [21.3] | -110.8 +- 57.4 [71.4] |
| Delta deaths: dp_lam0.001189 - q10y_recall | -161.2 +- 20.7 [20.5] | -148.0 +- 16.6 [20.8] | -39.8 +- 27.2 [21.4] | -67.1 +- 102.7 [71.3] |

Under full attendance on the same persons: dp_lam0.001561 2.29 / 920; q10y 2.58 / 1036; bestfixed_54_64_74 2.44 / 967; dp_lam0.001189 2.87 / 824.
- full attendance, dp_lam0.001561 - bestfixed_54_64_74: deaths -47.0 +- 20.7, colos -0.158
- full attendance, dp_lam0.001561 - q10y: deaths -115.5 +- 13.5, colos -0.290
- full attendance, dp_lam0.001189 - bestfixed_54_64_74: deaths -143.2 +- 17.4, colos +0.431
- full attendance, dp_lam0.001189 - q10y: deaths -211.8 +- 18.4, colos +0.299
- full attendance, dp_lam0.001189 - dp_lam0.001561: deaths -96.2 +- 23.2, colos +0.589

## All contrasts (deaths; colonoscopies), overall and top 20 %

- MCAR 0.72, dp_lam0.001561 - bestfixed_54_64_74_recall: all -21.2 +- 13.7 (-0.287 colos); top 20 % -281.4 +- 48.7 (+0.475 colos)
- MCAR 0.72, dp_lam0.001189 - bestfixed_54_64_74_recall: all -115.0 +- 18.6 (+0.266 colos); top 20 % -571.7 +- 50.2 (+1.080 colos)
- MCAR 0.72, dp_lam0.001189 - q10y_recall: all -161.2 +- 20.7 (+0.131 colos); top 20 % -617.1 +- 72.9 (+0.933 colos)
- MCAR 0.72, dp_lam0.001561 - q10y_recall: all -67.5 +- 12.5 (-0.423 colos); top 20 % -326.7 +- 67.4 (+0.328 colos)
- MCAR 0.72, dp_lam0.001561 - q10y_lost: all -250.8 +- 22.2 (+0.287 colos); top 20 % -1069.1 +- 35.8 (+1.034 colos)
- MCAR 0.72, dp_lam0.001189 - q10y_lost: all -344.5 +- 21.1 (+0.841 colos); top 20 % -1359.4 +- 67.3 (+1.639 colos)
- MCAR 0.72, bestfixed_54_64_74_recall - q10y_recall: all -46.2 +- 14.4 (-0.135 colos); top 20 % -45.3 +- 71.0 (-0.146 colos)
- MCAR 0.72, dp_lam0.001189 - dp_lam0.001561: all -93.8 +- 10.9 (+0.553 colos); top 20 % -290.3 +- 48.8 (+0.605 colos)
- MNAR 0.4/0.8, dp_lam0.001561 - bestfixed_54_64_74_recall: all -23.0 +- 14.1 (-0.340 colos); top 20 % -112.0 +- 68.6 (+0.073 colos)
- MNAR 0.4/0.8, dp_lam0.001189 - bestfixed_54_64_74_recall: all -84.5 +- 24.2 (+0.188 colos); top 20 % -317.6 +- 77.0 (+0.511 colos)
- MNAR 0.4/0.8, dp_lam0.001189 - q10y_recall: all -148.0 +- 16.6 (+0.049 colos); top 20 % -541.2 +- 59.1 (+0.348 colos)
- MNAR 0.4/0.8, dp_lam0.001561 - q10y_recall: all -86.5 +- 17.9 (-0.479 colos); top 20 % -335.6 +- 65.8 (-0.091 colos)
- MNAR 0.4/0.8, dp_lam0.001561 - q10y_lost: all -398.8 +- 18.4 (+0.222 colos); top 20 % -1736.3 +- 63.4 (+1.378 colos)
- MNAR 0.4/0.8, dp_lam0.001189 - q10y_lost: all -460.2 +- 30.6 (+0.749 colos); top 20 % -1942.0 +- 123.1 (+1.817 colos)
- MNAR 0.4/0.8, bestfixed_54_64_74_recall - q10y_recall: all -63.5 +- 22.8 (-0.139 colos); top 20 % -223.5 +- 88.3 (-0.164 colos)
- MNAR 0.4/0.8, dp_lam0.001189 - dp_lam0.001561: all -61.5 +- 23.5 (+0.527 colos); top 20 % -205.6 +- 73.6 (+0.439 colos)
- Strong MNAR 0.2/0.8, dp_lam0.001561 - bestfixed_54_64_74_recall: all +21.5 +- 23.3 (-0.394 colos); top 20 % +8.7 +- 64.3 (-0.204 colos)
- Strong MNAR 0.2/0.8, dp_lam0.001189 - bestfixed_54_64_74_recall: all -34.5 +- 20.2 (+0.106 colos); top 20 % -110.8 +- 57.4 (+0.083 colos)
- Strong MNAR 0.2/0.8, dp_lam0.001189 - q10y_recall: all -39.8 +- 27.2 (-0.043 colos); top 20 % -67.1 +- 102.7 (-0.129 colos)
- Strong MNAR 0.2/0.8, dp_lam0.001561 - q10y_recall: all +16.2 +- 28.7 (-0.543 colos); top 20 % +52.4 +- 124.7 (-0.416 colos)
- Strong MNAR 0.2/0.8, dp_lam0.001561 - q10y_lost: all -394.2 +- 28.7 (+0.198 colos); top 20 % -1859.6 +- 47.5 (+1.267 colos)
- Strong MNAR 0.2/0.8, dp_lam0.001189 - q10y_lost: all -450.2 +- 27.3 (+0.698 colos); top 20 % -1979.1 +- 48.0 (+1.554 colos)
- Strong MNAR 0.2/0.8, bestfixed_54_64_74_recall - q10y_recall: all -5.2 +- 22.5 (-0.148 colos); top 20 % +43.7 +- 97.7 (-0.212 colos)
- Strong MNAR 0.2/0.8, dp_lam0.001189 - dp_lam0.001561: all -56.0 +- 22.8 (+0.500 colos); top 20 % -119.5 +- 50.5 (+0.287 colos)

## Realised attendance (attended / due invitations)

- MCAR 0.72, 10-yearly, missed slot lost: all 0.720, top 20 % 0.720
- MCAR 0.72, 10-yearly + annual recall: all 0.720, top 20 % 0.720
- MCAR 0.72, Best fixed 54/64/74 + annual recall: all 0.720, top 20 % 0.719
- MCAR 0.72, Adaptive, lambda = 0.001561 (unchanged): all 0.720, top 20 % 0.720
- MCAR 0.72, Adaptive, lambda = 0.001189 (unchanged): all 0.720, top 20 % 0.720
- MNAR 0.4/0.8, 10-yearly, missed slot lost: all 0.722, top 20 % 0.400
- MNAR 0.4/0.8, 10-yearly + annual recall: all 0.671, top 20 % 0.401
- MNAR 0.4/0.8, Best fixed 54/64/74 + annual recall: all 0.672, top 20 % 0.400
- MNAR 0.4/0.8, Adaptive, lambda = 0.001561 (unchanged): all 0.651, top 20 % 0.400
- MNAR 0.4/0.8, Adaptive, lambda = 0.001189 (unchanged): all 0.659, top 20 % 0.401
- Strong MNAR 0.2/0.8, 10-yearly, missed slot lost: all 0.683, top 20 % 0.200
- Strong MNAR 0.2/0.8, 10-yearly + annual recall: all 0.526, top 20 % 0.201
- Strong MNAR 0.2/0.8, Best fixed 54/64/74 + annual recall: all 0.533, top 20 % 0.200
- Strong MNAR 0.2/0.8, Adaptive, lambda = 0.001561 (unchanged): all 0.520, top 20 % 0.201
- Strong MNAR 0.2/0.8, Adaptive, lambda = 0.001189 (unchanged): all 0.534, top 20 % 0.201
