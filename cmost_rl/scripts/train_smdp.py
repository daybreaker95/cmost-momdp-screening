"""Paired-rollout policy iteration of the interval policy for one lambda.

    python scripts/train_smdp.py --lam 0.003 --iters 8 --n_train 200000 --n_eval 100000
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from cmost_rl.train_smdp import SMDPTrainer
from cmost_rl.transitions import RewardSpec
from cmost_rl.smdp import SMDPPolicy, rule_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default=None)
    ap.add_argument('--lam', type=float, required=True)
    ap.add_argument('--w_death', type=float, default=1.0)
    ap.add_argument('--w_inc', type=float, default=0.415)
    ap.add_argument('--iters', type=int, default=8)
    ap.add_argument('--n_train', type=int, default=200_000)
    ap.add_argument('--n_eval', type=int, default=100_000)
    ap.add_argument('--n_eval_final', type=int, default=200_000)
    ap.add_argument('--chunk', type=int, default=25_000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--p_branch', type=float, default=0.5)
    ap.add_argument('--z', type=float, default=2.0)
    ap.add_argument('--n_min', type=int, default=30)
    ap.add_argument('--init', default='neutral', help="neutral (start 55, all 10y) | rule | path to a policy json")
    ap.add_argument('--seed_offset', type=int, default=0)
    ap.add_argument('--min_iter', type=int, default=4)
    ap.add_argument('--keep_iters', type=int, default=4)
    ap.add_argument('--steps', type=int, nargs='+', default=[4, 2, 2, 1, 1],
                    help='interval step per iteration (last value repeats); e.g. --steps 2 for a fixed step')
    ap.add_argument('--eval_offset', type=int, default=0, help='>0: validation seeds disjoint from the test seeds')
    ap.add_argument('--no_crn', action='store_true', help='ablation: clones do not share random numbers')
    args = ap.parse_args()
    name = args.name or f'smdp_lam{args.lam:g}_winc{args.w_inc:g}'
    rs = RewardSpec(lam=args.lam, w_death=args.w_death, w_inc=args.w_inc)
    if args.init == 'neutral':
        pol = SMDPPolicy()
    elif args.init == 'rule':
        pol = rule_policy()
    else:
        pol = SMDPPolicy.load(args.init)[0]
    tr = SMDPTrainer(name, rs, policy=pol, n_train=args.n_train, n_eval=args.n_eval, chunk=args.chunk,
                     workers=args.workers, p_branch=args.p_branch, z_thresh=args.z, n_min=args.n_min,
                     seed_offset=args.seed_offset, keep_iters=args.keep_iters, steps=tuple(args.steps),
                     eval_offset=args.eval_offset, crn=not args.no_crn)
    tr.run(n_iter=args.iters, n_eval_final=args.n_eval_final, min_iter=args.min_iter)


if __name__ == '__main__':
    main()
