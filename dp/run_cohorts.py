"""Simulate the estimation cohorts in the real engine (resumable).

  nh      : no screening, quarterly 18-state recorder  -> WAIT kernels
  screen  : randomised colonoscopy schedules + decision log -> SCREEN kernel,
            in two sub-cohorts of --screen-n persons on different seeds

python -m dp.run_cohorts --nh-n 2000000 --screen-n 1000000 --chunk 50000 --workers 6

The cohorts use the estimation seeds (engine_runner.ESTIMATION_BASE_SEED),
which no evaluation arm uses.
"""
from __future__ import annotations

import argparse
import time

from .engine_runner import run_arm, estimation_chunk_seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nh-n', type=int, default=2_000_000)
    ap.add_argument('--screen-n', type=int, default=1_000_000)
    ap.add_argument('--chunk', type=int, default=50_000)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--only', choices=['nh', 'screen'], default=None)
    a = ap.parse_args()
    t0 = time.time()
    if a.only in (None, 'nh'):
        print(f'== natural-history cohort n={a.nh_n:,}', flush=True)
        run_arm({'kind': 'none'}, 'nh_quarterly', a.nh_n, chunk=a.chunk, workers=a.workers,
                quarterly=True, keep_state_recorder=False,
                seeds=estimation_chunk_seeds(-(-a.nh_n // a.chunk)))
        print(f'   done ({time.time() - t0:.0f}s)', flush=True)
    if a.only in (None, 'screen'):
        print(f'== randomised-screening cohort n=2 x {a.screen_n:,}', flush=True)
        # quarterly recording + long intervals so that WAIT kernels conditional
        # on (years since last colonoscopy, last finding) can be estimated
        run_arm({'kind': 'record_screen', 'age_lo': 40, 'age_hi_first': 75, 'max_interval': 20, 'age_max': 80},
                'screen_random_q', a.screen_n, chunk=a.chunk, workers=a.workers, quarterly=True,
                seeds=estimation_chunk_seeds(-(-a.screen_n // a.chunk)))
        run_arm({'kind': 'record_screen', 'age_lo': 40, 'age_hi_first': 75, 'max_interval': 20, 'age_max': 80},
                'screen_random_q2', a.screen_n, chunk=a.chunk, workers=a.workers, quarterly=True,
                seeds=estimation_chunk_seeds(-(-a.screen_n // a.chunk), offset=500))
        print(f'   done ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
