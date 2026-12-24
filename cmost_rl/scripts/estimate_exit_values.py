"""Estimate P(CRC death | sex, age at diagnosis, stage) from all cached
baseline arms and save results/exit_values.npz (the exit-value table used to
Rao-Blackwellise the death outcome in the training reward).

    python scripts/estimate_exit_values.py --n 200000
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from cmost_rl import env
from cmost_rl.baselines import BASELINE_ARMS
from cmost_rl.exit_values import ExitValues, DEFAULT_PATH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200_000)
    ap.add_argument('--chunk', type=int, default=25_000)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    if os.path.exists(DEFAULT_PATH) and not args.force:
        ev = ExitValues.load(DEFAULT_PATH)
        print('exists:', DEFAULT_PATH); print(ev.summary()); return
    seeds = env.chunk_seeds(args.n // args.chunk)
    tags = [t for t in BASELINE_ARMS
            if all(os.path.exists(os.path.join(env.arm_dir(t), f'seed{s}_n{args.chunk}.npz')) for s in seeds)]
    print('arms used:', tags)
    ev = ExitValues.estimate([env.load_arm(t, args.n, args.chunk) for t in tags])
    ev.save(DEFAULT_PATH)
    print(ev.summary())


if __name__ == '__main__':
    main()
