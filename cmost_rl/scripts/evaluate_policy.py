"""Evaluate saved policies on the paired evaluation seeds.

    python scripts/evaluate_policy.py --policies results/policies/first_lam0.003_it4.npz --n 1000000
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from cmost_rl import env
from cmost_rl.agents.tabular_fqi import load_policy, spec_kwargs, describe_policy
from cmost_rl.common import RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policies', nargs='+', required=True)
    ap.add_argument('--n', type=int, default=1_000_000)
    ap.add_argument('--chunk', type=int, default=25_000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--adherence', type=float, default=1.0)
    ap.add_argument('--tag_suffix', default='')
    ap.add_argument('--risk_alpha', type=float, default=None, help='risk-heterogeneity scenario (see env.run_chunk)')
    ap.add_argument('--scen', default=None, help='scenario keys as JSON (see env.run_chunk)')
    args = ap.parse_args()
    xa = {} if args.risk_alpha is None else dict(risk_alpha=args.risk_alpha)
    if args.scen:
        xa.update(json.loads(args.scen))
    jobs = []
    tags = []
    from cmost_rl.smdp import SMDPPolicy
    for p in args.policies:
        tag = 'eval_' + os.path.splitext(os.path.basename(p))[0] + args.tag_suffix
        if p.endswith('.json'):
            sp, _ = SMDPPolicy.load(p)
            arm = dict(kind='smdp', policy=sp.to_dict(), p_branch=0.0, adherence=args.adherence, **xa)
        else:
            pol = load_policy(p)
            cfg = pol['meta'].get('cfg', {})
            arm = dict(kind='table', spec=spec_kwargs(pol['spec']), table=pol['table'], eps=0.0, p_random=0.0,
                       adherence=args.adherence, **xa,
                       **{k: int(cfg[k]) for k in ('max_colo', 'min_gap') if cfg.get(k)})
        jobs += env.job_list(arm, tag, args.n, args.chunk)
        tags.append(tag)
    env.run_jobs(jobs, workers=args.workers)
    base = env.aggregate(env.load_arm('none', args.n, args.chunk)) if os.path.isdir(env.arm_dir('none')) else None
    out = {}
    for tag in tags:
        r = env.aggregate(env.load_arm(tag, args.n, args.chunk))
        if base is not None:
            r.update(env.efficiency(r, base))
        out[tag] = r
        print(f"{tag}: colos {r['colos_per_person']:.3f} deaths/100k {r['crc_death_per_100k']:.1f} ({r['crc_death_se']:.1f}) "
              f"dx/100k {r['incidence_per_100k']:.1f} ({r['incidence_se']:.1f})"
              + (f" d.avert/1000c {r['deaths_averted_per_1000_colos']:.2f} dx.avert/1000c {r['cases_averted_per_1000_colos']:.2f}" if base else ''))
    with open(os.path.join(RESULTS, f'eval_policies_n{args.n}{args.tag_suffix}.json'), 'a') as f:
        f.write(json.dumps(out, default=float) + '\n')


if __name__ == '__main__':
    main()
