"""Lambda sweep: train one policy per lambda (sharing the experience pool),
then evaluate every final policy on the paired evaluation seeds.

    python scripts/sweep.py --lams 0.001 0.0015 0.0022 0.003 0.0045 0.0065 --iters 5 --n_train 200000
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from cmost_rl.train import Trainer, get_exit_values
from cmost_rl.transitions import RewardSpec
from cmost_rl.obs import ObsSpec
from cmost_rl.agents.tabular_fqi import FQIConfig, Experience
from cmost_rl.common import RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lams', type=float, nargs='+', required=True)
    ap.add_argument('--w_inc', type=float, default=0.415)
    ap.add_argument('--w_death', type=float, default=1.0)
    ap.add_argument('--iters', type=int, default=5)
    ap.add_argument('--n_train', type=int, default=200_000)
    ap.add_argument('--n_eval', type=int, default=100_000)
    ap.add_argument('--n_eval_final', type=int, default=200_000)
    ap.add_argument('--chunk', type=int, default=25_000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--kappa', type=float, default=30.0)
    ap.add_argument('--prefix', default='sw')
    ap.add_argument('--share_pool', action='store_true', help='carry the experience pool from one lambda to the next')
    ap.add_argument('--init_pool_tags', nargs='*', default=None,
                    help='experience files (results/experience/<tag>__*) to seed the pool, e.g. train_first_lam0.003_it0')
    ap.add_argument('--start_it', type=int, default=1, help='first iteration index (0 = pure random schedules)')
    args = ap.parse_args()
    ev = get_exit_values()
    spec = ObsSpec()
    pool = (Experience(spec), Experience(spec)) if (args.share_pool or args.init_pool_tags) else None
    if args.init_pool_tags:
        import glob
        from cmost_rl.train import EXP_DIR
        for t in args.init_pool_tags:
            for h, e in ((0, 'A'), (1, 'B')):
                for p in sorted(glob.glob(os.path.join(EXP_DIR, f'{t}__*_{e}.npz'))):
                    pool[h].merge(Experience.load(p))
        print(f'[sweep] initial pool: {pool[0].n_persons + pool[1].n_persons} persons', flush=True)
    out = {}
    for i, lam in enumerate(args.lams):
        name = f'{args.prefix}_lam{lam:g}_winc{args.w_inc:g}'
        rs = RewardSpec(lam=lam, w_death=args.w_death, w_inc=args.w_inc)
        tr = Trainer(name, rs, spec=spec, cfg=FQIConfig(kappa=args.kappa, kappa_coarse=args.kappa, age_bw=0),
                     n_train=args.n_train, n_eval=args.n_eval, chunk=args.chunk, workers=args.workers,
                     pool=pool, ev=ev, seed_offset=1_000_000 * (i + 1))
        if pool is not None and (pool[0].n_persons + pool[1].n_persons) > 0 and args.start_it > 0:
            tr.fit()                      # greedy table from the seeded pool before collecting on-policy data
            tr.eps_schedule = tr.eps_schedule[args.start_it:] or tr.eps_schedule[-1:]
            tr.p_random_schedule = tr.p_random_schedule[args.start_it:] or tr.p_random_schedule[-1:]
        hist = tr.run(n_iter=args.iters, n_eval_final=args.n_eval_final)
        out[name] = dict(lam=lam, history=hist)
        if args.share_pool:
            pool = tr.pool
        with open(os.path.join(RESULTS, f'sweep_{args.prefix}.json'), 'w') as f:
            json.dump(out, f, indent=1, default=float)


if __name__ == '__main__':
    main()
