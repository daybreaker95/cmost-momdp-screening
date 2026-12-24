# Finite-discrimination risk score (engine, n = 1,000,000 per arm)

Every score arm is solved at the shadow price that matches the latent-class policy's in-model colonoscopy volume (2.369 per person), so the levels differ in information and not in budget.

## Score calibration and the risk gradient it induces

| level | sigma | AUC (within sex, lifetime CRC) | RR top decile | RR bottom decile | top/bottom |
|---|---|---|---|---|---|
| uninformative | 60.00 | 0.507 | 1.04 | 0.95 | 1.1 |
| 0.55 | 9.39 | 0.550 | 1.33 | 0.74 | 1.8 |
| 0.60 | 4.49 | 0.599 | 1.76 | 0.55 | 3.2 |
| 0.65 | 2.63 | 0.650 | 2.32 | 0.43 | 5.4 |
| 0.70 | 1.52 | 0.700 | 3.08 | 0.36 | 8.6 |
| ceiling | 0.00 | 0.751 | 3.94 | 0.33 | 12.0 |

## Overall engine outcomes

| arm | AUC | colos/person | CRC deaths /100k (SE) | CRC dx /100k (SE) | deaths averted /1000 colos | paired vs q10y |
|---|---|---|---|---|---|---|
| none | - | 0.000 | 1887.0 (15.0) | 4556.3 (20.8) | nan | - |
| q10y | - | 2.574 | 1027.6 (8.5) | 2693.9 (15.4) | 3.34 | +0.0 +- 0.0 |
| dp_death_lam0.001561_q10y | - | 2.288 | 899.4 (10.0) | 2511.0 (15.0) | 4.32 | -128.2 +- 13.4 |
| score_0.55 | 0.550 | 2.276 | 892.4 (13.3) | 2485.5 (16.2) | 4.37 | -135.2 +- 13.8 |
| score_0.60 | 0.599 | 2.298 | 879.3 (7.9) | 2456.0 (14.4) | 4.38 | -148.3 +- 12.3 |
| score_0.65 | 0.650 | 2.257 | 859.6 (7.9) | 2400.8 (15.8) | 4.55 | -168.0 +- 7.8 |
| score_0.70 | 0.700 | 2.463 | 799.8 (7.4) | 2260.3 (15.5) | 4.41 | -227.8 +- 11.0 |
| score_ceiling | 0.751 | 2.665 | 735.9 (7.8) | 2108.2 (11.3) | 4.32 | -291.7 +- 11.0 |
| score_uninformative | 0.507 | 2.012 | 952.6 (9.1) | 2606.7 (16.6) | 4.64 | -75.0 +- 11.4 |
| dp_death_lam0.001561_obsclass | class known | 1.663 | 842.7 (8.7) | 2312.6 (13.9) | 6.28 | -184.9 +- 9.6 |

### q10y: by true risk class

| group | colos | CRC deaths /100k | CRC dx /100k |
|---|---|---|---|
| low (class 0, 50 %) | 2.58 | 575 | 1568 |
| mid (classes 1-2, 45 %) | 2.57 | 1021 | 2684 |
| high (classes 3-5, 5 %) | 2.48 | 5609 | 14049 |

### dp_death_lam0.001561_q10y: by true risk class

| group | colos | CRC deaths /100k | CRC dx /100k |
|---|---|---|---|
| low (class 0, 50 %) | 1.97 | 596 | 1579 |
| mid (classes 1-2, 45 %) | 2.35 | 967 | 2769 |
| high (classes 3-5, 5 %) | 4.92 | 3322 | 9510 |

### score_0.55: by true risk class

| group | colos | CRC deaths /100k | CRC dx /100k |
|---|---|---|---|
| low (class 0, 50 %) | 1.89 | 589 | 1573 |
| mid (classes 1-2, 45 %) | 2.42 | 965 | 2723 |
| high (classes 3-5, 5 %) | 4.88 | 3282 | 9482 |

### score_0.55: by observed score band

| band | share | colos | CRC deaths /100k | CRC dx /100k | P(true class 3-5) |
|---|---|---|---|---|---|
| 1 | 0.101 | 1.83 | 767 | 2139 | 0.023 |
| 2 | 0.100 | 1.93 | 832 | 2293 | 0.032 |
| 3 | 0.100 | 1.96 | 935 | 2445 | 0.036 |
| 4 | 0.100 | 1.98 | 903 | 2486 | 0.040 |
| 5 | 0.100 | 2.02 | 926 | 2585 | 0.046 |
| 6 | 0.100 | 2.07 | 867 | 2512 | 0.049 |
| 7 | 0.100 | 2.54 | 906 | 2521 | 0.055 |
| 8 | 0.100 | 2.59 | 934 | 2543 | 0.060 |
| 9 | 0.099 | 2.84 | 916 | 2593 | 0.069 |
| 10 | 0.050 | 2.97 | 874 | 2604 | 0.080 |
| 11 | 0.015 | 3.00 | 1071 | 2868 | 0.086 |
| 12 | 0.015 | 3.02 | 955 | 2978 | 0.092 |
| 13 | 0.010 | 3.08 | 974 | 2843 | 0.102 |
| 14 | 0.010 | 3.19 | 1024 | 2785 | 0.118 |

*Misclassified cells*: truly high-risk people in the lower half of the score (3.42 % of the population) receive 4.60 colonoscopies and die of CRC at 3500 per 100 000; truly low-risk people in the top two bands (0.63 %) receive 2.54 colonoscopies for a CRC mortality of 634.

### score_0.60: by true risk class

| group | colos | CRC deaths /100k | CRC dx /100k |
|---|---|---|---|
| low (class 0, 50 %) | 1.81 | 609 | 1625 |
| mid (classes 1-2, 45 %) | 2.52 | 950 | 2702 |
| high (classes 3-5, 5 %) | 5.20 | 2952 | 8551 |

### score_0.60: by observed score band

| band | share | colos | CRC deaths /100k | CRC dx /100k | P(true class 3-5) |
|---|---|---|---|---|---|
| 1 | 0.101 | 1.09 | 819 | 2187 | 0.008 |
| 2 | 0.100 | 1.79 | 765 | 2115 | 0.015 |
| 3 | 0.100 | 1.84 | 832 | 2234 | 0.022 |
| 4 | 0.100 | 1.93 | 809 | 2238 | 0.028 |
| 5 | 0.100 | 1.97 | 876 | 2455 | 0.035 |
| 6 | 0.100 | 2.22 | 924 | 2529 | 0.044 |
| 7 | 0.100 | 2.56 | 876 | 2499 | 0.053 |
| 8 | 0.100 | 2.91 | 910 | 2561 | 0.068 |
| 9 | 0.099 | 3.04 | 970 | 2744 | 0.086 |
| 10 | 0.050 | 3.42 | 989 | 2834 | 0.114 |
| 11 | 0.015 | 3.58 | 907 | 2856 | 0.139 |
| 12 | 0.015 | 3.74 | 1082 | 3092 | 0.153 |
| 13 | 0.010 | 4.00 | 1009 | 3364 | 0.173 |
| 14 | 0.010 | 4.39 | 1197 | 3550 | 0.230 |

*Misclassified cells*: truly high-risk people in the lower half of the score (2.73 % of the population) receive 4.65 colonoscopies and die of CRC at 3170 per 100 000; truly low-risk people in the top two bands (0.33 %) receive 3.33 colonoscopies for a CRC mortality of 845.

### score_0.65: by true risk class

| group | colos | CRC deaths /100k | CRC dx /100k |
|---|---|---|---|
| low (class 0, 50 %) | 1.56 | 605 | 1602 |
| mid (classes 1-2, 45 %) | 2.65 | 933 | 2659 |
| high (classes 3-5, 5 %) | 5.73 | 2743 | 8068 |

### score_0.65: by observed score band

| band | share | colos | CRC deaths /100k | CRC dx /100k | P(true class 3-5) |
|---|---|---|---|---|---|
| 1 | 0.101 | 0.70 | 722 | 1800 | 0.001 |
| 2 | 0.100 | 0.89 | 761 | 2023 | 0.004 |
| 3 | 0.100 | 1.61 | 738 | 2054 | 0.008 |
| 4 | 0.099 | 1.82 | 777 | 2153 | 0.013 |
| 5 | 0.100 | 1.92 | 849 | 2303 | 0.021 |
| 6 | 0.101 | 2.06 | 879 | 2352 | 0.030 |
| 7 | 0.100 | 2.57 | 863 | 2441 | 0.042 |
| 8 | 0.099 | 3.11 | 902 | 2563 | 0.065 |
| 9 | 0.100 | 3.42 | 957 | 2874 | 0.101 |
| 10 | 0.050 | 4.02 | 1021 | 3128 | 0.153 |
| 11 | 0.015 | 4.50 | 1141 | 3288 | 0.199 |
| 12 | 0.015 | 4.69 | 1371 | 3744 | 0.241 |
| 13 | 0.010 | 5.05 | 1196 | 3793 | 0.296 |
| 14 | 0.010 | 5.71 | 1411 | 4454 | 0.420 |

*Misclassified cells*: truly high-risk people in the lower half of the score (1.84 % of the population) receive 4.58 colonoscopies and die of CRC at 3256 per 100 000; truly low-risk people in the top two bands (0.11 %) receive 3.93 colonoscopies for a CRC mortality of 732.

### score_0.70: by true risk class

| group | colos | CRC deaths /100k | CRC dx /100k |
|---|---|---|---|
| low (class 0, 50 %) | 1.38 | 614 | 1598 |
| mid (classes 1-2, 45 %) | 3.17 | 861 | 2504 |
| high (classes 3-5, 5 %) | 6.93 | 2107 | 6694 |

### score_0.70: by observed score band

| band | share | colos | CRC deaths /100k | CRC dx /100k | P(true class 3-5) |
|---|---|---|---|---|---|
| 1 | 0.100 | 0.38 | 661 | 1639 | 0.000 |
| 2 | 0.100 | 0.69 | 666 | 1728 | 0.000 |
| 3 | 0.100 | 1.15 | 705 | 1902 | 0.001 |
| 4 | 0.100 | 1.64 | 684 | 1885 | 0.002 |
| 5 | 0.100 | 1.91 | 848 | 2153 | 0.005 |
| 6 | 0.100 | 2.63 | 772 | 2113 | 0.010 |
| 7 | 0.100 | 2.97 | 793 | 2353 | 0.021 |
| 8 | 0.100 | 3.42 | 812 | 2400 | 0.042 |
| 9 | 0.100 | 4.13 | 888 | 2712 | 0.091 |
| 10 | 0.050 | 5.03 | 999 | 3183 | 0.191 |
| 11 | 0.015 | 5.67 | 1128 | 3484 | 0.297 |
| 12 | 0.015 | 6.01 | 1332 | 4110 | 0.387 |
| 13 | 0.010 | 6.71 | 1357 | 4418 | 0.524 |
| 14 | 0.010 | 7.65 | 1635 | 5368 | 0.747 |

*Misclassified cells*: truly high-risk people in the lower half of the score (0.82 % of the population) receive 4.67 colonoscopies and die of CRC at 2352 per 100 000; truly low-risk people in the top two bands (0.01 %) receive 5.04 colonoscopies for a CRC mortality of 0.

### score_ceiling: by true risk class

| group | colos | CRC deaths /100k | CRC dx /100k |
|---|---|---|---|
| low (class 0, 50 %) | 0.79 | 629 | 1628 |
| mid (classes 1-2, 45 %) | 4.07 | 741 | 2232 |
| high (classes 3-5, 5 %) | 8.72 | 1756 | 5795 |

### score_ceiling: by observed score band

| band | share | colos | CRC deaths /100k | CRC dx /100k | P(true class 3-5) |
|---|---|---|---|---|---|
| 1 | 0.098 | 0.64 | 584 | 1500 | 0.000 |
| 2 | 0.100 | 0.64 | 575 | 1491 | 0.000 |
| 3 | 0.100 | 0.65 | 621 | 1620 | 0.000 |
| 4 | 0.100 | 0.72 | 670 | 1720 | 0.000 |
| 5 | 0.100 | 1.26 | 689 | 1800 | 0.000 |
| 6 | 0.100 | 2.98 | 638 | 1858 | 0.000 |
| 7 | 0.102 | 3.64 | 758 | 2186 | 0.000 |
| 8 | 0.101 | 3.97 | 802 | 2459 | 0.000 |
| 9 | 0.098 | 5.13 | 737 | 2307 | 0.000 |
| 10 | 0.050 | 5.14 | 807 | 2443 | 0.000 |
| 11 | 0.016 | 7.06 | 1029 | 3394 | 0.875 |
| 12 | 0.014 | 8.18 | 1544 | 5696 | 1.000 |
| 13 | 0.010 | 9.93 | 2113 | 6667 | 1.000 |
| 14 | 0.012 | 10.16 | 2499 | 7853 | 1.000 |


### score_uninformative: by true risk class

| group | colos | CRC deaths /100k | CRC dx /100k |
|---|---|---|---|
| low (class 0, 50 %) | 1.69 | 623 | 1616 |
| mid (classes 1-2, 45 %) | 2.12 | 1009 | 2840 |
| high (classes 3-5, 5 %) | 4.25 | 3737 | 10415 |

### score_uninformative: by observed score band

| band | share | colos | CRC deaths /100k | CRC dx /100k | P(true class 3-5) |
|---|---|---|---|---|---|
| 1 | 0.100 | 1.99 | 893 | 2486 | 0.045 |
| 2 | 0.100 | 1.99 | 922 | 2513 | 0.048 |
| 3 | 0.100 | 2.00 | 949 | 2540 | 0.048 |
| 4 | 0.100 | 2.00 | 933 | 2603 | 0.049 |
| 5 | 0.100 | 2.01 | 992 | 2653 | 0.050 |
| 6 | 0.100 | 2.00 | 951 | 2610 | 0.050 |
| 7 | 0.100 | 2.01 | 971 | 2620 | 0.050 |
| 8 | 0.100 | 2.02 | 992 | 2687 | 0.053 |
| 9 | 0.100 | 2.02 | 967 | 2654 | 0.053 |
| 10 | 0.050 | 2.02 | 995 | 2704 | 0.053 |
| 11 | 0.015 | 2.04 | 951 | 2650 | 0.055 |
| 12 | 0.015 | 2.05 | 864 | 2644 | 0.056 |
| 13 | 0.010 | 2.13 | 919 | 2969 | 0.057 |
| 14 | 0.010 | 2.53 | 940 | 2603 | 0.058 |

*Misclassified cells*: truly high-risk people in the lower half of the score (3.92 % of the population) receive 4.25 colonoscopies and die of CRC at 3706 per 100 000; truly low-risk people in the top two bands (0.93 %) receive 1.97 colonoscopies for a CRC mortality of 548.

### dp_death_lam0.001561_obsclass: by true risk class

| group | colos | CRC deaths /100k | CRC dx /100k |
|---|---|---|---|
| low (class 0, 50 %) | 0.00 | 713 | 1746 |
| mid (classes 1-2, 45 %) | 2.86 | 861 | 2513 |
| high (classes 3-5, 5 %) | 7.51 | 1976 | 6174 |
