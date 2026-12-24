"""Simulate the comparator arms on the paired evaluation seeds.

    python scripts/run_baselines.py --n 200000 --workers 8
    python scripts/run_baselines.py --n 1000000 --arms none q10y q5y --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from cmost_rl import env
from cmost_rl.baselines import BASELINE_ARMS
from cmost_rl.common import RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200_000)
    ap.add_argument('--chunk', type=int, default=25_000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--arms', nargs='*', default=None)
    args = ap.parse_args()
    arms = args.arms or list(BASELINE_ARMS)
    # one job list for all arms so the pool stays full
    jobs = []
    for tag in arms:
        jobs += env.job_list(BASELINE_ARMS[tag], tag, args.n, args.chunk)
    env.run_jobs(jobs, workers=args.workers)
    out = {}
    base = env.aggregate(env.load_arm('none', args.n, args.chunk)) if 'none' in arms or os.path.isdir(env.arm_dir('none')) else None
    for tag in arms:
        b = env.load_arm(tag, args.n, args.chunk)
        r = env.aggregate(b)
        if base is not None and tag != 'none':
            r.update(env.efficiency(r, base))
        out[tag] = r
        print(f"{tag:16s} colos {r['colos_per_person']:.3f}  deaths/100k {r['crc_death_per_100k']:7.1f} ({r['crc_death_se']:.1f})"
              f"  dx/100k {r['incidence_per_100k']:7.1f}"
              + (f"  d.avert/1000c {r['deaths_averted_per_1000_colos']:.2f}  dx.avert/1000c {r['cases_averted_per_1000_colos']:.2f}"
                 if 'deaths_averted_per_1000_colos' in r else ''), flush=True)
    with open(os.path.join(RESULTS, f'baselines_n{args.n}.json'), 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
