"""Latent risk classes (Supplementary Table S1): share of persons, range and
mean of CMOST's individual risk multiplier, and lifetime CRC incidence and
mortality without screening, among persons alive and undiagnosed at the age-40
decision in the never-screened estimation cohort (dp.run_cohorts --only nh).

python -m dp.risk_classes            # -> results/dp/risk_classes.json
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from .common import RES, RUNS, load_settings_pool, risk_class_of, risk_thresholds

CUTS = (0.5, 0.8, 0.95, 0.965, 0.98)
SNAPSHOT_ROW = 157                     # quarterly row of the age-40 decision (start of Q2 of age 40)


def main():
    pool = np.asarray(load_settings_pool(), float)
    thr = risk_thresholds(pool, CUTS)
    cls_pool = np.asarray(risk_class_of(pool, thr))
    paths = sorted(glob.glob(os.path.join(RUNS, 'nh_quarterly', '*.npz')))
    if not paths:
        raise SystemExit('no chunks in results/dp/runs/nh_quarterly; run python -m dp.run_cohorts --only nh first')
    k = len(CUTS) + 1
    n = np.zeros(k); dx = np.zeros(k); death = np.zeros(k); risk = np.zeros(k)
    for p in paths:
        with np.load(p) as z:
            ok = z['qr'][SNAPSHOT_ROW] <= 10                    # 0-10: alive and undiagnosed
            c = np.asarray(risk_class_of(z['risk'], thr))[ok]
            n += np.bincount(c, minlength=k)
            risk += np.bincount(c, weights=z['risk'][ok].astype(float), minlength=k)
            dx += np.bincount(c, weights=z['diagnosed'][ok], minlength=k)
            death += np.bincount(c, weights=z['crc_death'][ok], minlength=k)
    rows = [dict(risk_class=i, share_pct=100 * float((cls_pool == i).mean()), risk_min=float(pool[cls_pool == i].min()),
                 risk_max=float(pool[cls_pool == i].max()), risk_mean=risk[i] / n[i], persons=int(n[i]),
                 crc_incidence_pct=100 * dx[i] / n[i], crc_mortality_pct=100 * death[i] / n[i]) for i in range(k)]
    with open(os.path.join(RES, 'risk_classes.json'), 'w') as f:
        json.dump(dict(cuts=CUTS, rows=rows), f, indent=1)
    for r in rows:
        print('class {risk_class}: {share_pct:.1f} %, risk {risk_min:.3g}-{risk_max:.4g} (mean {risk_mean:.2f}), '
              'incidence {crc_incidence_pct:.2f} %, mortality {crc_mortality_pct:.2f} %'.format(**r))


if __name__ == '__main__':
    main()
