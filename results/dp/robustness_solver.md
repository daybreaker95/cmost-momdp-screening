# Solver robustness at lambda = 0.001561 (mortality objective, cap 1500)

| variant | p_ref | seed | in-model deaths /100k (pooled) | colos | objective | FIB gap | alphas = headline (m/f) | paths = headline (m/f) |
|---|---|---|---|---|---|---|---|---|
| headline | 0.12 | 0 | 880.5 | 2.369 | -0.012503 | 0.00711 | - | - |
| base | 0.12 | 0 | 880.5 | 2.369 | -0.012503 | 0.00711 | yes/yes | yes/yes |
| seed1 | 0.12 | 1 | 880.5 | 2.369 | -0.012503 | 0.00711 | no/no | yes/no |
| seed2 | 0.12 | 2 | 880.5 | 2.369 | -0.012503 | 0.00711 | no/no | yes/no |
| pref006 | 0.06 | 0 | 880.5 | 2.369 | -0.012503 | 0.00711 | no/no | yes/no |
| pref025 | 0.25 | 0 | 880.8 | 2.367 | -0.012504 | 0.00711 | no/no | no/no |

## Screening ages along canonical paths (male / female)

### headline
- all_normal: [49, 69, 78] / [58, 73]
- adenoma_then_normal: [49, 58, 67, 75] / [58, 63, 73, 80]
- multi_then_normal: [49, 50, 57, 64, 75] / [58, 59, 63, 69, 74, 79]
- advad_then_normal: [49, 52, 64, 75] / [58, 63, 73, 80]
- adenoma_adenoma: [49, 58, 67, 75] / [58, 63, 69, 76, 80]
- advad_advad: [49, 52, 53, 61, 67, 75] / [58, 63, 67, 71, 76, 80]

### base
- all_normal: [49, 69, 78] / [58, 73]
- adenoma_then_normal: [49, 58, 67, 75] / [58, 63, 73, 80]
- multi_then_normal: [49, 50, 57, 64, 75] / [58, 59, 63, 69, 74, 79]
- advad_then_normal: [49, 52, 64, 75] / [58, 63, 73, 80]
- adenoma_adenoma: [49, 58, 67, 75] / [58, 63, 69, 76, 80]
- advad_advad: [49, 52, 53, 61, 67, 75] / [58, 63, 67, 71, 76, 80]

### seed1
- all_normal: [49, 69, 78] / [58, 73]
- adenoma_then_normal: [49, 58, 67, 75] / [58, 63, 73, 80]
- multi_then_normal: [49, 50, 57, 64, 75] / [58, 59, 63, 70, 75, 79]
- advad_then_normal: [49, 52, 64, 75] / [58, 63, 73, 80]
- adenoma_adenoma: [49, 58, 67, 75] / [58, 63, 69, 76, 80]
- advad_advad: [49, 52, 53, 61, 67, 75] / [58, 63, 67, 71, 76, 80]

### seed2
- all_normal: [49, 69, 78] / [58, 73]
- adenoma_then_normal: [49, 58, 67, 75] / [58, 63, 73, 80]
- multi_then_normal: [49, 50, 57, 64, 75] / [58, 59, 63, 70, 74, 79]
- advad_then_normal: [49, 52, 64, 75] / [58, 63, 73, 80]
- adenoma_adenoma: [49, 58, 67, 75] / [58, 63, 69, 76, 80]
- advad_advad: [49, 52, 53, 61, 67, 75] / [58, 63, 67, 71, 76, 80]

### pref006
- all_normal: [49, 69, 78] / [58, 73]
- adenoma_then_normal: [49, 58, 67, 75] / [58, 63, 73, 80]
- multi_then_normal: [49, 50, 57, 64, 75] / [58, 59, 63, 70, 74, 79]
- advad_then_normal: [49, 52, 64, 75] / [58, 63, 73, 80]
- adenoma_adenoma: [49, 58, 67, 75] / [58, 63, 69, 76, 80]
- advad_advad: [49, 52, 53, 61, 67, 75] / [58, 63, 67, 72, 79]

### pref025
- all_normal: [49, 69, 78] / [58, 73]
- adenoma_then_normal: [49, 58, 67, 75] / [58, 63, 73, 80]
- multi_then_normal: [49, 53, 61, 67, 75] / [58, 60, 65, 70, 74, 79]
- advad_then_normal: [49, 52, 64, 75] / [58, 63, 73, 80]
- adenoma_adenoma: [49, 58, 67, 75] / [58, 63, 69, 74, 79]
- advad_advad: [49, 52, 53, 61, 67, 75] / [58, 63, 66, 72, 76, 80]

## Engine (n = 200,000, paired with the headline arm)

| arm | colos | CRC deaths /100k (SE) | paired vs headline arm | identical outcomes | counters |
|---|---|---|---|---|---|
| none | 0.000 | 1873.5 (31.3) |  |  |  |
| q10y | 2.576 | 1029.0 (22.6) |  |  |  |
| dp_death_lam0.001561_q10y | 2.287 | 940.0 (9.6) | +0.0 +- 0.0 | True | {'n_decisions': 6839955, 'n_fallback_wait': 0, 'n_policy_calls': 6839955, 'n_impossible': 0, 'n_lowmass6': 0, 'n_lowmass12': 0, 'n_missed': 0} |
| dp_death_lam0.001561_q10y_rerun | 2.287 | 940.0 (9.6) | +0.0 +- 0.0 | True | {'n_decisions': 6839955, 'n_fallback_wait': 0, 'n_policy_calls': 6839955, 'n_impossible': 0, 'n_lowmass6': 0, 'n_lowmass12': 0, 'n_missed': 0} |
| rob_base_lam0.001561 | 2.287 | 940.0 (9.6) | +0.0 +- 0.0 | True | {'n_decisions': 6839955, 'n_fallback_wait': 0, 'n_policy_calls': 6839955, 'n_impossible': 0, 'n_lowmass6': 0, 'n_lowmass12': 0, 'n_missed': 0} |
| rob_seed1_lam0.001561 | 2.288 | 910.5 (29.0) | -29.5 +- 32.0 | False | {'n_decisions': 6841864, 'n_fallback_wait': 0, 'n_policy_calls': 6841864, 'n_impossible': 0, 'n_lowmass6': 0, 'n_lowmass12': 0, 'n_missed': 0} |
| rob_seed2_lam0.001561 | 2.288 | 910.0 (19.3) | -30.0 +- 19.0 | False | {'n_decisions': 6840582, 'n_fallback_wait': 0, 'n_policy_calls': 6840582, 'n_impossible': 0, 'n_lowmass6': 0, 'n_lowmass12': 0, 'n_missed': 0} |
| rob_pref006_lam0.001561 | 2.287 | 918.0 (33.7) | -22.0 +- 30.4 | False | {'n_decisions': 6840523, 'n_fallback_wait': 0, 'n_policy_calls': 6840523, 'n_impossible': 0, 'n_lowmass6': 0, 'n_lowmass12': 0, 'n_missed': 0} |
| rob_pref025_lam0.001561 | 2.289 | 889.0 (14.8) | -51.0 +- 13.7 | False | {'n_decisions': 6842225, 'n_fallback_wait': 0, 'n_policy_calls': 6842225, 'n_impossible': 0, 'n_lowmass6': 0, 'n_lowmass12': 0, 'n_missed': 0} |

## Belief-set coverage (base re-solve, male / female)

- sex 1: 2,302,846 belief points over 1809 keys; on-policy weighted mean L1 0.0000 (p95 0.0000, max 0.736); one-step deviations: mean 0.0069, p95 0.0359, max 1.941, mass within 0.01 / 0.05 / 0.10: 93.1 / 96.0 / 97.8 %
- sex 2: 2,302,581 belief points over 1809 keys; on-policy weighted mean L1 0.0000 (p95 0.0000, max 0.609); one-step deviations: mean 0.0044, p95 0.0000, max 1.818, mass within 0.01 / 0.05 / 0.10: 95.6 / 97.9 / 98.7 %
