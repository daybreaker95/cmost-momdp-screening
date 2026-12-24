"""Quarterly-recorded evaluation arms: none_qr, q10y_qr and q5y_qr.

The same persons and schedules as the arms none, q10y and q5y, with the
engine's quarter-resolved state recorder attached.  They give the age-40
snapshot mask of Table 1A (persons alive and undiagnosed at the first decision)
and the engine curves of Figure 2 (dp.validate).

python -m dp.run_quarterly --n 1000000 --workers 6
"""
from __future__ import annotations

import argparse

from .engine_runner import run_arm

ARMS = {'none_qr': {'kind': 'none'},
        'q10y_qr': {'kind': 'fixed', 'ages': [50, 60, 70]},
        'q5y_qr': {'kind': 'fixed', 'ages': [50, 55, 60, 65, 70, 75]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1_000_000)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    for tag, arm in ARMS.items():
        run_arm(arm, tag, a.n, workers=a.workers, quarterly=True, keep_state_recorder=False)


if __name__ == '__main__':
    main()
