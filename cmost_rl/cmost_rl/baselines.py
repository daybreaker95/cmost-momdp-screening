"""Comparator arms.

* guideline schedules (10-yearly 50/60/70, 5-yearly 50-75, USPSTF 45-75)
* the optimal FIXED schedules of Zaika et al. 2024 (PLOS ONE 19:e0304374,
  Table 1; US population, CMOSTv3) for 1-4 colonoscopies and each objective
* the best fixed schedules found by the exhaustive in-model search of the
  MOMDP pipeline (dp/) at the 10-y and 5-y volumes
* a finding-based rule (first colonoscopy at `start`; next interval by the
  last finding) -- the transparent surveillance-style comparator
"""
from __future__ import annotations

BASELINE_ARMS = {
    'none': {'kind': 'none'},
    'q10y': {'kind': 'fixed', 'ages': [50, 60, 70]},
    'q5y': {'kind': 'fixed', 'ages': [50, 55, 60, 65, 70, 75]},
    'q10y_45': {'kind': 'fixed', 'ages': [45, 55, 65, 75]},
    # Zaika et al. 2024, Table 1 (optimal ages per objective)
    'zaika1_inc': {'kind': 'fixed', 'ages': [61]},
    'zaika1_mort': {'kind': 'fixed', 'ages': [63]},
    'zaika2_inc': {'kind': 'fixed', 'ages': [53, 69]},
    'zaika2_mort': {'kind': 'fixed', 'ages': [55, 71]},
    'zaika3_lyg': {'kind': 'fixed', 'ages': [44, 57, 69]},
    'zaika3_inc': {'kind': 'fixed', 'ages': [48, 63, 73]},
    'zaika3_mort': {'kind': 'fixed', 'ages': [50, 65, 76]},
    'zaika3_bal': {'kind': 'fixed', 'ages': [49, 64, 75]},
    'zaika4_lyg': {'kind': 'fixed', 'ages': [40, 51, 61, 72]},
    'zaika4_inc': {'kind': 'fixed', 'ages': [45, 57, 67, 77]},
    'zaika4_mort': {'kind': 'fixed', 'ages': [47, 59, 69, 79]},
    # the same fixed schedules with CMOST's built-in post-polypectomy surveillance switched on
    # (Zaika et al. simulated USMSTF surveillance after detected lesions)
    'q10y_surv': {'kind': 'fixed', 'ages': [50, 60, 70], 'surveillance': True},
    'zaika1_mort_surv': {'kind': 'fixed', 'ages': [63], 'surveillance': True},
    'zaika2_mort_surv': {'kind': 'fixed', 'ages': [55, 71], 'surveillance': True},
    'zaika3_mort_surv': {'kind': 'fixed', 'ages': [50, 65, 76], 'surveillance': True},
    'zaika3_inc_surv': {'kind': 'fixed', 'ages': [48, 63, 73], 'surveillance': True},
    'zaika4_mort_surv': {'kind': 'fixed', 'ages': [47, 59, 69, 79], 'surveillance': True},
    # ... with surveillance stopped at age 80, the upper age of every programme / learned policy
    'q10y_surv80': {'kind': 'fixed', 'ages': [50, 60, 70], 'surveillance': True, 'surv_age_max': 80},
    'zaika1_mort_surv80': {'kind': 'fixed', 'ages': [63], 'surveillance': True, 'surv_age_max': 80},
    'zaika2_mort_surv80': {'kind': 'fixed', 'ages': [55, 71], 'surveillance': True, 'surv_age_max': 80},
    'zaika3_mort_surv80': {'kind': 'fixed', 'ages': [50, 65, 76], 'surveillance': True, 'surv_age_max': 80},
    'zaika3_inc_surv80': {'kind': 'fixed', 'ages': [48, 63, 73], 'surveillance': True, 'surv_age_max': 80},
    'zaika4_mort_surv80': {'kind': 'fixed', 'ages': [47, 59, 69, 79], 'surveillance': True, 'surv_age_max': 80},
    # exhaustive in-model best fixed schedules (dp/fixed_search)
    'bestfixed_q10y': {'kind': 'fixed', 'ages': [54, 64, 74]},
    'bestfixed_q5y': {'kind': 'fixed', 'ages': [48, 54, 60, 66, 72, 78]},
    # finding-based surveillance rule
    'rule52': {'kind': 'rule', 'start': 52, 'intervals': [10, 5, 3, 3], 'age_max': 80},
}

ZAIKA_TABLE1 = {   # reductions reported by Zaika et al. (their engine, CMOSTv3), for reference
    'zaika1_inc': dict(inc=39.8, mort=44.6), 'zaika1_mort': dict(inc=39.4, mort=44.7),
    'zaika2_inc': dict(inc=52.1, mort=58.3), 'zaika2_mort': dict(inc=51.9, mort=58.5),
    'zaika3_lyg': dict(inc=56.3, mort=62.2), 'zaika3_inc': dict(inc=57.6, mort=64.3),
    'zaika3_mort': dict(inc=57.4, mort=64.8), 'zaika3_bal': dict(inc=57.5, mort=64.7),
    'q10y': dict(inc=56.8, mort=63.0),
    'zaika4_lyg': dict(inc=59.8, mort=66.1), 'zaika4_inc': dict(inc=60.9, mort=68.4),
    'zaika4_mort': dict(inc=60.7, mort=69.0),
}
