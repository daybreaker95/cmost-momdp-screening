"""Train one policy (one lambda) with the growing-batch tabular FQI.

    python scripts/train.py --lam 0.003 --w_inc 0.415 --iters 5 --n_train 200000 --n_eval 100000
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from cmost_rl.train import Trainer
from cmost_rl.transitions import RewardSpec
from cmost_rl.obs import ObsSpec
from cmost_rl.agents.tabular_fqi import FQIConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default=None)
    ap.add_argument('--lam', type=float, required=True)
    ap.add_argument('--w_death', type=float, default=1.0)
    ap.add_argument('--w_inc', type=float, default=0.415)
    ap.add_argument('--w_comp', type=float, default=1.0)
    ap.add_argument('--iters', type=int, default=5)
    ap.add_argument('--n_train', type=int, default=200_000)
    ap.add_argument('--n_eval', type=int, default=100_000)
    ap.add_argument('--n_eval_final', type=int, default=None)
    ap.add_argument('--chunk', type=int, default=25_000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--kappa', type=float, default=30.0)
    ap.add_argument('--k_max', type=int, default=25)
    ap.add_argument('--seed_offset', type=int, default=0)
    ap.add_argument('--n_colo_cap', type=int, default=3)
    ap.add_argument('--n_pos_cap', type=int, default=2)
    ap.add_argument('--no_worst', action='store_true')
    args = ap.parse_args()
    name = args.name or f'lam{args.lam:g}_winc{args.w_inc:g}'
    rs = RewardSpec(lam=args.lam, w_death=args.w_death, w_inc=args.w_inc, w_comp=args.w_comp)
    spec = ObsSpec(n_colo_cap=args.n_colo_cap, n_pos_cap=args.n_pos_cap, use_worst=not args.no_worst)
    tr = Trainer(name, rs, spec=spec, cfg=FQIConfig(kappa=args.kappa, kappa_coarse=args.kappa),
                 n_train=args.n_train, n_eval=args.n_eval, chunk=args.chunk, workers=args.workers,
                 k_max=args.k_max, seed_offset=args.seed_offset)
    tr.run(n_iter=args.iters, n_eval_final=args.n_eval_final)


if __name__ == '__main__':
    main()
