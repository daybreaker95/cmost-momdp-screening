# Age-at-diagnosis decomposition of the matched-volume contrast (engine, n = 1,000,000 per arm, paired seeds)

## Arms

| arm | colos/person | colos 41-50 | colos 51-60 | colos 61-70 | colos 71-80 | CRC dx /100k | CRC deaths /100k | screen-detected dx | symptomatic dx | screen-detected CF | symptomatic CF |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q10y_surv_act | 2.946 | 0.936 | 0.931 | 0.868 | 0.211 | 2371.7 | 880.8 | 535.4 | 1836.3 | 0.220 | 0.415 |
| rule_52_10_5_3_3_act | 2.890 | 0.000 | 1.060 | 0.992 | 0.838 | 2355.5 | 854.8 | 603.0 | 1752.5 | 0.229 | 0.409 |
| dp_death_lam0.001189_act | 2.875 | 0.467 | 0.580 | 0.943 | 0.884 | 2300.0 | 817.2 | 670.1 | 1629.9 | 0.229 | 0.407 |

## Diagnoses / CRC deaths per 100k (case fatality) by detection mode and age at diagnosis

| cell | q10y_surv_act | rule_52_10_5_3_3_act | dp_death_lam0.001189_act |
|---|---|---|---|
| screen|<60 | 134 / 33 (0.246) | 155 / 41 (0.264) | 160 / 45 (0.283) |
| screen|60-69 | 166 / 36 (0.215) | 176 / 38 (0.215) | 209 / 47 (0.225) |
| screen|70-79 | 228 / 48 (0.210) | 262 / 57 (0.219) | 257 / 52 (0.204) |
| screen|>=80 | 8 / 2 (0.211) | 11 / 2 (0.198) | 45 / 9 (0.199) |
| symptomatic|<60 | 404 / 136 (0.338) | 429 / 147 (0.344) | 429 / 146 (0.340) |
| symptomatic|60-69 | 241 / 88 (0.363) | 240 / 83 (0.345) | 262 / 91 (0.349) |
| symptomatic|70-79 | 356 / 119 (0.334) | 322 / 105 (0.326) | 322 / 107 (0.334) |
| symptomatic|>=80 | 836 / 420 (0.502) | 762 / 381 (0.501) | 617 / 319 (0.517) |

## Paired contrast rule_52_10_5_3_3_act - q10y_surv_act

d CRC deaths -26.0 +- 12.4 /100k; d CRC dx -16.2 +- 16.1; d colonoscopies -0.056 per person

composition term (d n x reference CF): -25.5; within-cell CF term: -0.5

| cell | d dx /100k | composition | within-cell | d deaths /100k |
|---|---|---|---|---|
| screen|<60 | +21.0 | +5.2 | +2.7 | +7.9 |
| screen|60-69 | +10.1 | +2.2 | +0.0 | +2.2 |
| screen|70-79 | +33.5 | +7.0 | +2.5 | +9.5 |
| screen|>=80 | +3.0 | +0.6 | -0.1 | +0.5 |
| symptomatic|<60 | +25.2 | +8.5 | +2.6 | +11.1 |
| symptomatic|60-69 | -0.4 | -0.1 | -4.4 | -4.5 |
| symptomatic|70-79 | -34.1 | -11.4 | -2.6 | -14.0 |
| symptomatic|>=80 | -74.5 | -37.4 | -1.3 | -38.7 |

## Paired contrast dp_death_lam0.001189_act - q10y_surv_act

d CRC deaths -63.6 +- 11.3 /100k; d CRC dx -71.7 +- 11.8; d colonoscopies -0.072 per person

composition term (d n x reference CF): -75.6; within-cell CF term: +12.0

| cell | d dx /100k | composition | within-cell | d deaths /100k |
|---|---|---|---|---|
| screen|<60 | +26.1 | +6.4 | +6.0 | +12.4 |
| screen|60-69 | +42.6 | +9.2 | +2.0 | +11.2 |
| screen|70-79 | +28.9 | +6.1 | -1.4 | +4.7 |
| screen|>=80 | +37.1 | +7.8 | -0.5 | +7.3 |
| symptomatic|<60 | +25.1 | +8.5 | +1.1 | +9.6 |
| symptomatic|60-69 | +21.0 | +7.6 | -3.8 | +3.8 |
| symptomatic|70-79 | -33.7 | -11.3 | -0.2 | -11.5 |
| symptomatic|>=80 | -218.8 | -109.9 | +8.8 | -101.1 |
