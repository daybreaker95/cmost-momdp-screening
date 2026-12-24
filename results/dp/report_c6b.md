# dp pipeline report (c6b)

## Headline engine evaluation (n=1,000,000 per arm, paired chunk seeds)

| arm | colos/person | CRC death/100k | SE | incidence/100k | SE | death red. % | inc red. % | deaths averted /1000 colos | cases averted /1000 colos | LYG/1000 | comp death/100k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.000 | 1887.0 | 15.0 | 4556.3 | 20.8 | None | None | None | None | None | 0.6 |
| q10y | 2.574 | 1027.6 | 8.5 | 2693.9 | 15.4 | 45.5 | 40.9 | 3.338 | 7.234 | 129.3 | 8.1 |
| q5y | 4.984 | 789.6 | 9.8 | 2233.9 | 12.4 | 58.2 | 51.0 | 2.202 | 4.659 | 155.3 | 15.9 |
| rule_52_10_5_3_3 | 2.890 | 854.8 | 9.5 | 2355.5 | 17.5 | 54.7 | 48.3 | 3.572 | 7.615 | 121.9 | 9.2 |
| dp_death_lam0.000525_q5y | 5.275 | 643.1 | 10.0 | 1998.7 | 16.5 | 65.9 | 56.1 | 2.358 | 4.849 | 162.0 | 15.6 |
| dp_death_lam0.00069_q5y | 4.581 | 681.4 | 7.4 | 2048.1 | 15.0 | 63.9 | 55.0 | 2.632 | 5.475 | 142.1 | 17.4 |
| dp_death_lam0.001561_q10y | 2.288 | 899.4 | 10.0 | 2511.0 | 15.0 | 52.3 | 44.9 | 4.317 | 8.941 | 100.2 | 8.3 |
| dp_death_lam0.001561_obsclass | 1.663 | 842.7 | 8.7 | 2312.6 | 13.9 | 55.3 | 49.2 | 6.278 | 13.488 | 118.9 | 7.4 |
| dp_inc_lam0.001724_q5y | 5.150 | 665.2 | 7.6 | 1995.7 | 13.8 | 64.7 | 56.2 | 2.373 | 4.972 | 155.5 | 17.8 |
| dp_inc_lam0.002264_q5y | 4.078 | 734.9 | 10.4 | 2106.3 | 15.7 | 61.1 | 53.8 | 2.825 | 6.007 | 151.9 | 15.0 |
| dp_inc_lam0.005125_q10y | 2.164 | 919.1 | 12.0 | 2473.0 | 19.8 | 51.3 | 45.7 | 4.473 | 9.627 | 115.1 | 7.2 |
| dp_inc_lam0.005125_obsclass | 1.729 | 855.9 | 10.8 | 2330.8 | 14.9 | 54.6 | 48.8 | 5.964 | 12.873 | 137.0 | 6.5 |
| bestfixed_q10y_54_64_74 | 2.443 | 981.3 | 9.7 | 2616.6 | 18.2 | 48.0 | 42.6 | 3.708 | 7.941 | 122.5 | 7.4 |
| bestfixed_q5y_48_54_60_66_72_78 | 4.880 | 721.6 | 7.6 | 2131.8 | 15.5 | 61.8 | 53.2 | 2.388 | 4.969 | 150.5 | 15.1 |

## Lambda grid, objective = death (engine, n=200,000 per arm)

| arm | colos/person | CRC death/100k | SE | incidence/100k | SE | death red. % | inc red. % | deaths averted /1000 colos | cases averted /1000 colos | LYG/1000 | comp death/100k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.000 | 1873.5 | 31.3 | 4535.0 | 53.2 | None | None | None | None | None | 1.0 |
| q10y | 2.576 | 1029.0 | 22.6 | 2720.0 | 3.4 | 45.1 | 40.0 | 3.278 | 7.045 | 123.0 | 8.5 |
| q5y | 4.988 | 786.0 | 31.5 | 2244.5 | 35.4 | 58.0 | 50.5 | 2.180 | 4.592 | 134.5 | 14.0 |
| c6b_death_lam0.0004 | 6.113 | 618.5 | 39.6 | 1938.0 | 40.6 | 67.0 | 57.3 | 2.053 | 4.248 | 137.4 | 20.0 |
| c6b_death_lam0.000525 | 5.271 | 643.5 | 19.0 | 1978.0 | 46.0 | 65.7 | 56.4 | 2.333 | 4.851 | 123.1 | 20.0 |
| c6b_death_lam0.00069 | 4.582 | 707.0 | 23.8 | 2043.0 | 41.5 | 62.3 | 55.0 | 2.546 | 5.439 | 116.0 | 15.0 |
| c6b_death_lam0.000905 | 3.721 | 757.5 | 19.2 | 2163.5 | 25.1 | 59.6 | 52.3 | 2.999 | 6.373 | 58.9 | 13.0 |
| c6b_death_lam0.001189 | 2.875 | 816.5 | 11.0 | 2296.0 | 37.0 | 56.4 | 49.4 | 3.677 | 7.789 | 104.3 | 11.0 |
| c6b_death_lam0.001561 | 2.279 | 915.5 | 20.7 | 2465.0 | 31.5 | 51.1 | 45.6 | 4.204 | 9.083 | 84.6 | 12.0 |
| c6b_death_lam0.00205 | 1.962 | 958.0 | 20.6 | 2621.5 | 31.7 | 48.9 | 42.2 | 4.666 | 9.752 | 63.8 | 8.0 |
| c6b_death_lam0.002691 | 1.812 | 970.5 | 13.2 | 2635.0 | 32.4 | 48.2 | 41.9 | 4.982 | 10.483 | 80.3 | 6.5 |
| c6b_death_lam0.003534 | 1.081 | 1179.0 | 34.8 | 3003.0 | 59.1 | 37.1 | 33.8 | 6.424 | 14.172 | 16.9 | 6.0 |
| c6b_death_lam0.00464 | 1.012 | 1221.0 | 32.8 | 3106.5 | 53.3 | 34.8 | 31.5 | 6.449 | 14.118 | 23.2 | 4.0 |
| c6b_death_lam0.006093 | 0.807 | 1328.0 | 32.5 | 3461.5 | 35.7 | 29.1 | 23.7 | 6.757 | 13.297 | 34.7 | 3.0 |
| c6b_death_lam0.008 | 0.000 | 1873.5 | 31.3 | 4535.0 | 53.2 | 0.0 | 0.0 | nan | nan | 0.0 | 1.0 |

### Frontier interpolated at the comparator volumes (death)

| comparator | colos | comparator deaths | policy deaths (interp.) | comparator dx | policy dx (interp.) |
|---|---|---|---|---|---|
| q10y | 2.576 | 1029 +- 23 | 866 +- 21 | 2720 +- 3 | 2381 +- 37 |
| q5y | 4.988 | 786 +- 31 | 670 +- 24 | 2244 +- 35 | 2005 +- 46 |

## In-model frontier, objective = death (exact, sex-pooled)

| lambda | colos | death/100k | inc/100k | LY | objective |
|---|---|---|---|---|---|
| 0.0004 | 6.324 | 530 | 1687 | 39.444 | -0.007829 |
| 0.000525 | 5.459 | 574 | 1774 | 39.504 | -0.008610 |
| 0.00069 | 4.756 | 620 | 1849 | 39.554 | -0.009478 |
| 0.000905 | 3.868 | 693 | 1999 | 39.616 | -0.010431 |
| 0.001189 | 2.978 | 792 | 2201 | 39.560 | -0.011466 |
| 0.001561 | 2.360 | 882 | 2401 | 39.562 | -0.012504 |
| 0.00205 | 2.032 | 942 | 2555 | 39.592 | -0.013582 |
| 0.002691 | 1.872 | 980 | 2637 | 39.583 | -0.014835 |
| 0.003534 | 1.121 | 1214 | 3105 | 39.503 | -0.016100 |
| 0.00464 | 1.047 | 1244 | 3212 | 39.480 | -0.017298 |
| 0.006093 | 0.834 | 1360 | 3532 | 39.504 | -0.018678 |
| 0.008 | 0.000 | 1934 | 4641 | 39.441 | -0.019345 |

## Lambda grid, objective = inc (engine, n=200,000 per arm)

| arm | colos/person | CRC death/100k | SE | incidence/100k | SE | death red. % | inc red. % | deaths averted /1000 colos | cases averted /1000 colos | LYG/1000 | comp death/100k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.000 | 1873.5 | 31.3 | 4535.0 | 53.2 | None | None | None | None | None | 1.0 |
| q10y | 2.576 | 1029.0 | 22.6 | 2720.0 | 3.4 | 45.1 | 40.0 | 3.278 | 7.045 | 123.0 | 8.5 |
| q5y | 4.988 | 786.0 | 31.5 | 2244.5 | 35.4 | 58.0 | 50.5 | 2.180 | 4.592 | 134.5 | 14.0 |
| c6b_inc_lam0.001 | 6.216 | 640.0 | 16.6 | 1932.5 | 25.7 | 65.8 | 57.4 | 1.984 | 4.187 | 148.3 | 23.0 |
| c6b_inc_lam0.001313 | 5.716 | 646.5 | 28.7 | 1920.0 | 19.7 | 65.5 | 57.7 | 2.147 | 4.575 | 170.8 | 19.5 |
| c6b_inc_lam0.001724 | 5.149 | 686.0 | 8.3 | 2009.0 | 11.4 | 63.4 | 55.7 | 2.306 | 4.906 | 141.3 | 18.5 |
| c6b_inc_lam0.002264 | 4.077 | 710.0 | 10.7 | 2091.5 | 49.1 | 62.1 | 53.9 | 2.854 | 5.993 | 132.6 | 19.0 |
| c6b_inc_lam0.002972 | 3.900 | 718.5 | 40.7 | 2097.5 | 54.0 | 61.6 | 53.7 | 2.961 | 6.249 | 131.4 | 16.0 |
| c6b_inc_lam0.003903 | 3.024 | 795.5 | 14.9 | 2235.0 | 18.7 | 57.5 | 50.7 | 3.564 | 7.605 | 108.3 | 9.5 |
| c6b_inc_lam0.005125 | 2.162 | 908.0 | 25.2 | 2460.5 | 36.9 | 51.5 | 45.7 | 4.466 | 9.595 | 82.4 | 7.0 |
| c6b_inc_lam0.006729 | 2.002 | 942.0 | 19.4 | 2516.5 | 28.2 | 49.7 | 44.5 | 4.653 | 10.083 | 69.8 | 4.5 |
| c6b_inc_lam0.008835 | 1.970 | 896.5 | 19.9 | 2495.5 | 11.7 | 52.1 | 45.0 | 4.960 | 10.355 | 115.1 | 8.0 |
| c6b_inc_lam0.011601 | 1.117 | 1182.5 | 18.1 | 3053.5 | 37.2 | 36.9 | 32.7 | 6.188 | 13.268 | 60.7 | 5.0 |
| c6b_inc_lam0.015232 | 1.056 | 1178.5 | 26.4 | 3015.5 | 68.4 | 37.1 | 33.5 | 6.584 | 14.395 | 36.5 | 4.5 |
| c6b_inc_lam0.02 | 0.523 | 1546.0 | 34.0 | 3785.0 | 34.6 | 17.5 | 16.5 | 6.256 | 14.327 | 4.0 | 2.5 |

### Frontier interpolated at the comparator volumes (inc)

| comparator | colos | comparator deaths | policy deaths (interp.) | comparator dx | policy dx (interp.) |
|---|---|---|---|---|---|
| q10y | 2.576 | 1029 +- 23 | 854 +- 25 | 2720 +- 3 | 2352 +- 37 |
| q5y | 4.988 | 786 +- 31 | 690 +- 11 | 2244 +- 35 | 2021 +- 49 |

## In-model frontier, objective = inc (exact, sex-pooled)

| lambda | colos | death/100k | inc/100k | LY | objective |
|---|---|---|---|---|---|
| 0.001 | 6.399 | 528 | 1600 | 39.362 | -0.027680 |
| 0.001313 | 5.895 | 551 | 1641 | 39.396 | -0.029667 |
| 0.001724 | 5.320 | 584 | 1704 | 39.439 | -0.032051 |
| 0.002264 | 4.231 | 666 | 1860 | 39.496 | -0.034838 |
| 0.002972 | 4.050 | 685 | 1906 | 39.538 | -0.037946 |
| 0.003903 | 3.130 | 778 | 2116 | 39.567 | -0.041152 |
| 0.005125 | 2.234 | 912 | 2391 | 39.542 | -0.044473 |
| 0.006729 | 2.070 | 939 | 2467 | 39.559 | -0.047990 |
| 0.008835 | 2.035 | 946 | 2488 | 39.553 | -0.052321 |
| 0.011601 | 1.155 | 1208 | 3058 | 39.506 | -0.056061 |
| 0.015232 | 1.094 | 1225 | 3123 | 39.498 | -0.060149 |
| 0.02 | 0.551 | 1554 | 3806 | 39.460 | -0.064625 |

## In-model best fixed schedules by volume (deaths objective)

| colos | death/100k | inc/100k | ages |
|---|---|---|---|
| 0.81 | 1460 | 3653 | [68] |
| 1.47 | 1194 | 3217 | [64, 78] |
| 2.00 | 1135 | 3171 | [66, 78, 80] |
| 2.47 | 964 | 2619 | [54, 65, 76] |
| 2.99 | 892 | 2584 | [56, 65, 77, 80] |
| 3.40 | 841 | 2310 | [49, 58, 67, 76] |
| 3.91 | 793 | 2310 | [56, 62, 68, 74, 80] |
| 4.10 | 756 | 2189 | [48, 56, 64, 72, 80] |
| 4.89 | 706 | 2092 | [50, 56, 62, 68, 74, 80] |
| 5.05 | 697 | 2028 | [48, 54, 60, 66, 72, 78] |
| 5.82 | 657 | 1967 | [49, 54, 59, 64, 69, 74, 79] |
| 6.48 | 637 | 1997 | [52, 56, 60, 64, 68, 72, 76, 80] |
| 6.70 | 617 | 1918 | [45, 50, 55, 60, 65, 70, 75, 80] |
| 7.46 | 585 | 1876 | [48, 52, 56, 60, 64, 68, 72, 76, 80] |
| 7.69 | 601 | 1863 | [46, 50, 54, 58, 62, 66, 70, 74, 78] |
| 8.35 | 604 | 1941 | [51, 54, 57, 60, 63, 66, 69, 72, 75, 78] |

## Policy structure (screening ages along canonical observation paths)

### dp_death_lam0.000525_q5y

*male* - in-model: deaths 549/100k, dx 1774/100k, colos 5.462, FIB gap 0.00364

| observation path | screening ages |
|---|---|
| all_normal | [40, 52, 61, 69, 75, 78] |
| adenoma_then_normal | [40, 43, 52, 61, 67, 75, 78] |
| multi_then_normal | [40, 42, 48, 52, 57, 61, 67, 74, 78, 80] |
| advad_then_normal | [40, 41, 52, 58, 64, 67, 75, 78] |
| adenoma_adenoma | [40, 43, 50, 56, 61, 67, 74, 78, 80] |
| advad_advad | [40, 41, 42, 48, 52, 57, 61, 67, 74, 78, 80] |
| class 0 known, all normal | [40, 52, 60, 69, 75, 78] |
| class 1 known, all normal | [40, 52, 61, 67, 74, 76] |
| class 2 known, all normal | [40, 52, 58, 63, 67, 74, 76, 78] |
| class 3 known, all normal | [40, 52, 57, 61, 67, 71, 75, 79, 80] |
| class 4 known, all normal | [40, 52, 57, 61, 66, 71, 76, 78, 79] |
| class 5 known, all normal | [40, 52, 55, 61, 66, 67, 71, 74, 77, 78, 79, 80] |

*female* - in-model: deaths 600/100k, dx 1770/100k, colos 5.460, FIB gap 0.00391

| observation path | screening ages |
|---|---|
| all_normal | [43, 54, 64, 72, 76, 80] |
| adenoma_then_normal | [43, 47, 52, 58, 66, 71, 76, 80] |
| multi_then_normal | [43, 44, 47, 52, 57, 61, 65, 70, 73, 78, 79] |
| advad_then_normal | [43, 44, 47, 52, 58, 65, 71, 76, 80] |
| adenoma_adenoma | [43, 47, 50, 54, 58, 63, 69, 73, 78, 80] |
| advad_advad | [43, 44, 45, 48, 52, 58, 62, 66, 71, 74, 78, 79] |
| class 0 known, all normal | [43, 58, 66, 74, 80] |
| class 1 known, all normal | [43, 58, 67, 74, 78, 80] |
| class 2 known, all normal | [43, 52, 58, 67, 71, 76, 79] |
| class 3 known, all normal | [43, 47, 52, 58, 62, 66, 71, 74, 78, 79] |
| class 4 known, all normal | [43, 45, 50, 54, 59, 63, 66, 70, 73, 76, 79, 80] |
| class 5 known, all normal | [43, 46, 50, 54, 59, 61, 63, 67, 71, 74, 78, 79] |

engine: colonoscopies per 1000 persons by age: 40:477, 43:514, 47:23, 50:9, 52:465, 53:11, 54:455, 55:13, 56:50, 57:8, 58:49, 59:7, 61:422, 63:16, 64:403, 65:16, 66:33, 67:119, 69:301, 70:44, 71:44, 72:328, 73:43, 74:54, 75:210, 76:367, 77:10, 78:325, 79:48, 80:386

engine: number of colonoscopies per person: 0:3.7%, 1:3.6%, 2:5.9%, 3:9.0%, 4:9.1%, 5:8.5%, 6:38.9%, 7:12.4%, 8:4.0%, 9:2.1%, 10:0.8%, 11:0.5%, 12:0.4%, 13:0.4%, 14:0.4%, 15:0.3%, 16:0.1%

engine: findings per colonoscopy: normal:82.9%, adenoma:13.3%, multi:2.5%, advad:1.2%, exit:0.2%

### dp_death_lam0.00069_q5y

*male* - in-model: deaths 578/100k, dx 1799/100k, colos 4.998, FIB gap 0.00438

| observation path | screening ages |
|---|---|
| all_normal | [40, 52, 61, 69, 76] |
| adenoma_then_normal | [40, 43, 52, 61, 67, 75, 78] |
| multi_then_normal | [40, 42, 48, 52, 57, 61, 67, 74, 78, 80] |
| advad_then_normal | [40, 41, 52, 61, 67, 75, 78] |
| adenoma_adenoma | [40, 43, 50, 57, 61, 67, 74, 78, 80] |
| advad_advad | [40, 41, 42, 48, 52, 57, 61, 67, 74, 76] |
| class 0 known, all normal | [40, 52, 69, 78] |
| class 1 known, all normal | [40, 52, 61, 67, 74, 76] |
| class 2 known, all normal | [40, 52, 58, 63, 67, 75, 78] |
| class 3 known, all normal | [40, 52, 57, 61, 67, 71, 76, 79, 80] |
| class 4 known, all normal | [40, 52, 57, 61, 66, 73, 78, 79] |
| class 5 known, all normal | [40, 52, 57, 61, 67, 71, 73, 77, 78, 79, 80] |

*female* - in-model: deaths 662/100k, dx 1899/100k, colos 4.512, FIB gap 0.00466

| observation path | screening ages |
|---|---|
| all_normal | [47, 58, 69, 74, 80] |
| adenoma_then_normal | [47, 50, 58, 65, 71, 76, 80] |
| multi_then_normal | [47, 48, 52, 58, 61, 65, 71, 76, 80] |
| advad_then_normal | [47, 51, 58, 65, 71, 76, 80] |
| adenoma_adenoma | [47, 50, 55, 58, 63, 71, 76, 80] |
| advad_advad | [47, 51, 52, 58, 61, 65, 71, 76, 79] |
| class 0 known, all normal | [47, 62, 74] |
| class 1 known, all normal | [47, 58, 69, 74, 80] |
| class 2 known, all normal | [47, 54, 63, 69, 73, 78, 79] |
| class 3 known, all normal | [47, 52, 58, 63, 70, 73, 78, 79] |
| class 4 known, all normal | [47, 51, 57, 61, 65, 69, 73, 76, 79, 80] |
| class 5 known, all normal | [47, 50, 54, 60, 63, 65, 69, 72, 76, 78, 79] |

engine: colonoscopies per 1000 persons by age: 40:477, 43:30, 47:481, 50:30, 51:8, 52:446, 53:9, 55:10, 56:50, 57:9, 58:457, 59:7, 60:5, 61:392, 63:74, 64:11, 65:22, 66:7, 67:117, 69:623, 70:38, 71:54, 72:13, 73:40, 74:309, 75:54, 76:258, 77:12, 78:122, 79:40, 80:361

engine: number of colonoscopies per person: 0:4.2%, 1:4.1%, 2:7.5%, 3:8.4%, 4:12.5%, 5:43.2%, 6:8.5%, 7:5.4%, 8:3.0%, 9:1.1%, 10:0.6%, 11:0.5%, 12:0.3%, 13:0.2%, 14:0.2%, 15:0.2%

engine: findings per colonoscopy: normal:81.6%, adenoma:13.9%, multi:2.9%, advad:1.4%, exit:0.2%

### dp_death_lam0.001561_q10y

*male* - in-model: deaths 816/100k, dx 2307/100k, colos 2.648, FIB gap 0.00698

| observation path | screening ages |
|---|---|
| all_normal | [49, 69, 78] |
| adenoma_then_normal | [49, 58, 67, 75] |
| multi_then_normal | [49, 50, 57, 64, 75] |
| advad_then_normal | [49, 52, 64, 75] |
| adenoma_adenoma | [49, 58, 67, 75] |
| advad_advad | [49, 52, 53, 61, 67, 75] |
| class 0 known, all normal | [49, 78] |
| class 1 known, all normal | [49, 67, 76] |
| class 2 known, all normal | [49, 58, 67, 75, 80] |
| class 3 known, all normal | [49, 57, 67, 71, 78, 80] |
| class 4 known, all normal | [49, 54, 61, 67, 75, 79] |
| class 5 known, all normal | [49, 54, 61, 67, 71, 76, 78, 79, 80] |

*female* - in-model: deaths 945/100k, dx 2488/100k, colos 2.090, FIB gap 0.00723

| observation path | screening ages |
|---|---|
| all_normal | [58, 73] |
| adenoma_then_normal | [58, 63, 73, 80] |
| multi_then_normal | [58, 59, 63, 69, 74, 79] |
| advad_then_normal | [58, 63, 73, 80] |
| adenoma_adenoma | [58, 63, 69, 76, 80] |
| advad_advad | [58, 63, 67, 71, 76, 80] |
| class 0 known, all normal | [58, 72] |
| class 1 known, all normal | [58, 71, 80] |
| class 2 known, all normal | [58, 67, 73, 79] |
| class 3 known, all normal | [58, 63, 70, 73, 79] |
| class 4 known, all normal | [58, 63, 69, 73, 76, 79, 80] |
| class 5 known, all normal | [58, 63, 69, 74, 78, 79] |

engine: colonoscopies per 1000 persons by age: 49:461, 50:6, 52:10, 57:6, 58:503, 61:10, 63:54, 64:15, 67:41, 69:332, 71:17, 72:7, 73:365, 74:6, 75:94, 76:17, 78:184, 79:31, 80:105

engine: number of colonoscopies per person: 0:7.8%, 1:15.9%, 2:38.3%, 3:26.6%, 4:6.7%, 5:2.2%, 6:0.8%, 7:0.7%, 8:0.4%, 9:0.2%, 10:0.3%, 11:0.1%

engine: findings per colonoscopy: normal:74.8%, adenoma:17.1%, multi:4.8%, advad:3.1%, exit:0.3%

### dp_death_lam0.001561_obsclass

*male* - in-model: deaths 920/100k, dx 2882/100k, colos 4.439, FIB gap 0.00690

| observation path | screening ages |
|---|---|
| all_normal | [49, 69, 78] |
| adenoma_then_normal | [49, 58, 67, 75] |
| multi_then_normal | [49, 53, 61, 67, 75] |
| advad_then_normal | [49, 52, 64, 75] |
| adenoma_adenoma | [49, 58, 67, 75] |
| advad_advad | [49, 52, 53, 61, 67, 75] |
| class 0 known, all normal | [] |
| class 1 known, all normal | [57, 67, 76] |
| class 2 known, all normal | [41, 56, 66, 75, 80] |
| class 3 known, all normal | [40, 48, 57, 67, 71, 79, 80] |
| class 4 known, all normal | [40, 46, 53, 59, 61, 65, 75, 79] |
| class 5 known, all normal | [40, 44, 52, 57, 64, 67, 71, 72, 77, 78, 79, 80] |

*female* - in-model: deaths 1067/100k, dx 3022/100k, colos 4.701, FIB gap 0.00765

| observation path | screening ages |
|---|---|
| all_normal | [58, 73] |
| adenoma_then_normal | [58, 63, 73, 80] |
| multi_then_normal | [58, 59, 63, 69, 74, 79] |
| advad_then_normal | [58, 63, 73, 80] |
| adenoma_adenoma | [58, 63, 69, 76, 80] |
| advad_advad | [58, 63, 67, 71, 76, 80] |
| class 0 known, all normal | [] |
| class 1 known, all normal | [58, 73, 80] |
| class 2 known, all normal | [43, 58, 67, 73, 79] |
| class 3 known, all normal | [41, 50, 59, 60, 71, 74, 79] |
| class 4 known, all normal | [40, 45, 53, 59, 64, 69, 73, 78, 80] |
| class 5 known, all normal | [40, 45, 49, 54, 60, 63, 67, 72, 78, 79] |

engine: colonoscopies per 1000 persons by age: 40:41, 41:79, 43:80, 44:6, 45:11, 48:9, 50:12, 51:12, 53:14, 55:6, 56:63, 57:144, 58:211, 59:14, 60:5, 61:30, 63:7, 64:14, 65:9, 66:58, 67:176, 68:7, 69:17, 70:6, 71:30, 72:16, 73:143, 74:7, 75:52, 76:95, 77:14, 78:18, 79:95, 80:142

engine: number of colonoscopies per person: 0:53.9%, 1:5.1%, 2:6.6%, 3:17.3%, 4:5.1%, 5:8.2%, 6:0.6%, 7:0.6%, 8:0.7%, 9:0.7%, 10:0.3%, 11:0.5%, 12:0.4%, 13:0.1%

engine: findings per colonoscopy: normal:60.6%, adenoma:28.1%, multi:7.0%, advad:4.0%, exit:0.3%

### dp_inc_lam0.001724_q5y

*male* - in-model: deaths 582/100k, dx 1735/100k, colos 4.987, FIB gap 0.00970

| observation path | screening ages |
|---|---|
| all_normal | [40, 49, 61, 69, 75] |
| adenoma_then_normal | [40, 44, 52, 58, 64, 67, 75] |
| multi_then_normal | [40, 41, 46, 52, 57, 61, 67, 75, 76] |
| advad_then_normal | [40, 41, 49, 56, 61, 67, 75] |
| adenoma_adenoma | [40, 44, 49, 53, 56, 61, 67, 75, 76] |
| advad_advad | [40, 41, 42, 46, 52, 57, 61, 67, 75, 76] |
| class 0 known, all normal | [40, 49, 61, 69, 76] |
| class 1 known, all normal | [40, 49, 56, 61, 67, 76] |
| class 2 known, all normal | [40, 49, 53, 56, 61, 67, 75, 78] |
| class 3 known, all normal | [40, 49, 52, 57, 61, 67, 71, 75, 79, 80] |
| class 4 known, all normal | [40, 49, 53, 56, 61, 65, 67, 72, 76, 79] |
| class 5 known, all normal | [40, 49, 53, 56, 61, 65, 67, 71, 72, 76, 78, 79, 80] |

*female* - in-model: deaths 587/100k, dx 1673/100k, colos 5.653, FIB gap 0.01131

| observation path | screening ages |
|---|---|
| all_normal | [43, 50, 58, 67, 74, 80] |
| adenoma_then_normal | [43, 47, 52, 58, 63, 69, 73, 80] |
| multi_then_normal | [43, 44, 47, 50, 54, 58, 63, 67, 73, 78, 79] |
| advad_then_normal | [43, 44, 47, 52, 58, 63, 69, 73, 80] |
| adenoma_adenoma | [43, 47, 50, 54, 58, 63, 67, 73, 78] |
| advad_advad | [43, 44, 45, 47, 52, 58, 61, 64, 71, 74, 78, 79] |
| class 0 known, all normal | [43, 54, 64, 73] |
| class 1 known, all normal | [43, 50, 58, 67, 74, 80] |
| class 2 known, all normal | [43, 51, 54, 58, 63, 67, 73, 78, 79] |
| class 3 known, all normal | [43, 47, 52, 58, 61, 64, 71, 74, 78, 79] |
| class 4 known, all normal | [43, 45, 50, 54, 57, 60, 63, 67, 71, 72, 75, 78, 80] |
| class 5 known, all normal | [43, 45, 48, 51, 55, 57, 59, 61, 62, 65, 68, 72, 75, 78, 79] |

engine: colonoscopies per 1000 persons by age: 40:477, 41:7, 43:486, 44:32, 47:23, 49:438, 50:462, 52:45, 53:10, 54:9, 55:26, 56:45, 57:13, 58:472, 59:5, 61:409, 62:11, 63:49, 64:24, 65:19, 66:6, 67:495, 69:294, 70:42, 71:27, 72:10, 73:85, 74:306, 75:282, 76:38, 77:14, 78:142, 79:52, 80:276

engine: number of colonoscopies per person: 0:3.7%, 1:2.2%, 2:5.3%, 3:7.9%, 4:10.2%, 5:26.4%, 6:30.1%, 7:6.2%, 8:2.9%, 9:1.6%, 10:0.7%, 11:0.5%, 12:0.4%, 13:0.4%, 14:0.4%, 15:0.4%, 16:0.3%, 17:0.2%

engine: findings per colonoscopy: normal:82.9%, adenoma:13.1%, multi:2.6%, advad:1.2%, exit:0.1%

### dp_inc_lam0.002264_q5y

*male* - in-model: deaths 639/100k, dx 1836/100k, colos 4.321, FIB gap 0.01180

| observation path | screening ages |
|---|---|
| all_normal | [40, 49, 65, 75] |
| adenoma_then_normal | [40, 44, 52, 61, 67, 75] |
| multi_then_normal | [40, 42, 48, 52, 57, 61, 67, 75] |
| advad_then_normal | [40, 43, 52, 61, 67, 75] |
| adenoma_adenoma | [40, 44, 50, 56, 61, 67, 75] |
| advad_advad | [40, 43, 44, 51, 57, 61, 67, 75] |
| class 0 known, all normal | [40, 49, 65, 76] |
| class 1 known, all normal | [40, 49, 61, 67, 76] |
| class 2 known, all normal | [40, 49, 56, 61, 67, 75, 78] |
| class 3 known, all normal | [40, 49, 52, 57, 61, 67, 71, 76, 79, 80] |
| class 4 known, all normal | [40, 49, 52, 57, 61, 65, 67, 75, 79] |
| class 5 known, all normal | [40, 49, 53, 56, 61, 65, 67, 71, 72, 77, 78, 79, 80] |

*female* - in-model: deaths 694/100k, dx 1883/100k, colos 4.141, FIB gap 0.01365

| observation path | screening ages |
|---|---|
| all_normal | [47, 58, 67, 76] |
| adenoma_then_normal | [47, 50, 54, 58, 67, 73, 80] |
| multi_then_normal | [47, 48, 52, 57, 60, 63, 67, 73, 78] |
| advad_then_normal | [47, 50, 54, 60, 67, 73, 80] |
| adenoma_adenoma | [47, 50, 55, 58, 63, 67, 73, 78] |
| advad_advad | [47, 50, 51, 57, 60, 65, 70, 73, 78] |
| class 0 known, all normal | [47, 62, 73] |
| class 1 known, all normal | [47, 58, 67, 73, 80] |
| class 2 known, all normal | [47, 54, 58, 63, 69, 73, 79] |
| class 3 known, all normal | [47, 51, 57, 60, 65, 70, 73, 75, 79] |
| class 4 known, all normal | [47, 50, 54, 59, 61, 63, 67, 71, 74, 77, 80] |
| class 5 known, all normal | [47, 50, 54, 59, 61, 63, 65, 68, 72, 75, 78, 79] |

engine: colonoscopies per 1000 persons by age: 40:477, 44:28, 47:482, 49:428, 50:39, 52:29, 54:25, 55:7, 56:45, 57:14, 58:453, 59:6, 60:8, 61:69, 63:40, 64:14, 65:345, 67:450, 68:64, 69:32, 70:30, 71:23, 72:10, 73:79, 74:18, 75:292, 76:298, 77:11, 78:113, 79:43, 80:79

engine: number of colonoscopies per person: 0:4.2%, 1:3.4%, 2:9.2%, 3:13.0%, 4:44.0%, 5:11.6%, 6:6.4%, 7:3.3%, 8:1.5%, 9:0.8%, 10:0.6%, 11:0.4%, 12:0.5%, 13:0.4%, 14:0.3%, 15:0.3%, 16:0.2%

engine: findings per colonoscopy: normal:80.6%, adenoma:14.4%, multi:3.3%, advad:1.5%, exit:0.2%

### dp_inc_lam0.005125_q10y

*male* - in-model: deaths 882/100k, dx 2353/100k, colos 2.289, FIB gap 0.01925

| observation path | screening ages |
|---|---|
| all_normal | [49, 69] |
| adenoma_then_normal | [49, 56, 67, 75] |
| multi_then_normal | [49, 50, 57, 61, 67, 75] |
| advad_then_normal | [49, 52, 61, 67, 75] |
| adenoma_adenoma | [49, 56, 61, 67, 75] |
| advad_advad | [49, 52, 53, 57, 64, 75] |
| class 0 known, all normal | [49, 66] |
| class 1 known, all normal | [49, 61, 72] |
| class 2 known, all normal | [49, 58, 64, 75] |
| class 3 known, all normal | [49, 57, 65, 72, 76, 80] |
| class 4 known, all normal | [49, 55, 61, 67, 75, 79] |
| class 5 known, all normal | [49, 55, 61, 67, 71, 77, 78, 79, 80] |

*female* - in-model: deaths 940/100k, dx 2425/100k, colos 2.183, FIB gap 0.02164

| observation path | screening ages |
|---|---|
| all_normal | [54, 72] |
| adenoma_then_normal | [54, 58, 67, 76] |
| multi_then_normal | [54, 55, 60, 64, 71, 74, 79] |
| advad_then_normal | [54, 58, 65, 73, 80] |
| adenoma_adenoma | [54, 58, 63, 71, 79] |
| advad_advad | [54, 58, 59, 63, 69, 73, 79] |
| class 0 known, all normal | [54, 72] |
| class 1 known, all normal | [54, 65, 74] |
| class 2 known, all normal | [54, 63, 72, 79] |
| class 3 known, all normal | [54, 60, 64, 71, 74, 79] |
| class 4 known, all normal | [54, 60, 64, 68, 72, 76, 79, 80] |
| class 5 known, all normal | [54, 60, 63, 68, 72, 75, 79] |

engine: colonoscopies per 1000 persons by age: 49:461, 50:6, 52:10, 54:471, 56:47, 57:6, 58:47, 61:25, 63:12, 64:14, 65:8, 67:72, 69:325, 70:6, 71:17, 72:364, 73:17, 75:98, 76:28, 77:6, 78:54, 79:23, 80:28

engine: number of colonoscopies per person: 0:6.9%, 1:16.0%, 2:55.7%, 3:11.2%, 4:5.1%, 5:2.2%, 6:0.8%, 7:0.5%, 8:0.5%, 9:0.4%, 10:0.3%, 11:0.2%, 12:0.1%

engine: findings per colonoscopy: normal:74.6%, adenoma:17.0%, multi:5.2%, advad:3.0%, exit:0.2%

### dp_inc_lam0.005125_obsclass

*male* - in-model: deaths 916/100k, dx 2695/100k, colos 4.623, FIB gap 0.02046

| observation path | screening ages |
|---|---|
| all_normal | [49, 69] |
| adenoma_then_normal | [49, 56, 67, 75] |
| multi_then_normal | [49, 50, 57, 61, 67, 75] |
| advad_then_normal | [49, 52, 61, 67, 75] |
| adenoma_adenoma | [49, 56, 61, 67, 75] |
| advad_advad | [49, 52, 53, 57, 64, 75] |
| class 0 known, all normal | [] |
| class 1 known, all normal | [49, 61, 72] |
| class 2 known, all normal | [41, 56, 66, 75] |
| class 3 known, all normal | [42, 48, 59, 65, 72, 76, 80] |
| class 4 known, all normal | [40, 46, 53, 57, 61, 65, 72, 78, 79] |
| class 5 known, all normal | [40, 44, 51, 55, 61, 67, 70, 71, 72, 73, 77, 78, 79, 80] |

*female* - in-model: deaths 1036/100k, dx 2797/100k, colos 5.034, FIB gap 0.02397

| observation path | screening ages |
|---|---|
| all_normal | [54, 72] |
| adenoma_then_normal | [54, 58, 67, 76] |
| multi_then_normal | [54, 55, 60, 63, 69, 74, 79] |
| advad_then_normal | [54, 58, 65, 73, 80] |
| adenoma_adenoma | [54, 58, 63, 69, 78] |
| advad_advad | [54, 58, 60, 63, 69, 74, 79] |
| class 0 known, all normal | [] |
| class 1 known, all normal | [58, 73, 80] |
| class 2 known, all normal | [43, 58, 67, 73, 79] |
| class 3 known, all normal | [41, 50, 58, 63, 72, 75, 79] |
| class 4 known, all normal | [40, 45, 50, 54, 59, 63, 67, 71, 76, 79, 80] |
| class 5 known, all normal | [40, 41, 50, 54, 60, 63, 68, 72, 76, 79] |

engine: colonoscopies per 1000 persons by age: 40:34, 41:84, 42:8, 43:76, 44:12, 45:6, 47:5, 48:8, 49:141, 50:20, 51:12, 53:10, 54:9, 55:9, 56:62, 57:13, 58:232, 59:24, 60:20, 61:126, 63:12, 64:12, 65:17, 66:58, 67:74, 68:8, 69:11, 70:16, 71:10, 72:88, 73:174, 74:5, 75:55, 76:31, 77:9, 78:24, 79:74, 80:129

engine: number of colonoscopies per person: 0:53.1%, 1:4.3%, 2:6.6%, 3:17.8%, 4:6.9%, 5:7.2%, 6:0.6%, 7:0.5%, 8:0.7%, 9:0.5%, 10:0.5%, 11:0.4%, 12:0.5%, 13:0.3%, 14:0.1%

engine: findings per colonoscopy: normal:62.3%, adenoma:27.0%, multi:6.7%, advad:3.7%, exit:0.3%
