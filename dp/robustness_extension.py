"""Solver-variant and tau-restricted re-solves of the headline price extended
from 200,000 to 1,000,000 evaluation persons (footnotes of Supplementary
Tables S13 and S14).

dp.robustness and dp.tau_sensitivity deploy each re-solve on the first four
evaluation chunks (200,000 persons), where a paired difference from the
headline arm rests on four chunk pairs. This script runs the same arms on all
twenty chunks and reports the paired differences from the headline arm and
from 10-yearly screening on 1,000,000 persons.

python -m dp.robustness_extension --run --workers 6
python -m dp.robustness_extension --analyse
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .common import RES
from .engine_runner import run_arm, job_list, load_chunk, aggregate
from .paired_tables import paired
from .sweep import policy_path

LAM = 0.001561
HEADLINE = 'dp_death_lam0.001561_q10y'
ARMS = {f'rob_{v}_lam{LAM:g}': f'c6bhi_rob_{v}' for v in ('base', 'seed1', 'seed2', 'pref006', 'pref025')}
ARMS[f'tau20_lam{LAM:g}'] = 'c6btau20hi'


def arm_of(pol_tag):
    return {'kind': 'policy', 'policy_male': policy_path('death', LAM, 1, pol_tag),
            'policy_female': policy_path('death', LAM, 2, pol_tag), 'observed_class': False}


def paths(tag, n):
    return [j['out_path'] for j in job_list({'kind': 'none'}, tag, n, 50_000)]


def load(tag, n):
    out = {}
    for p in paths(tag, n):
        d = load_chunk(p)
        out[d['summary']['seed']] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--n', type=int, default=1_000_000)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    if a.run:
        for tag, pol in ARMS.items():
            print(f'== {tag}', flush=True)
            run_arm(arm_of(pol), tag, a.n, chunk=50_000, workers=a.workers)
    if a.analyse:
        H = load(HEADLINE, a.n); Q = load('q10y', a.n)
        out = dict(n=a.n, headline=aggregate(paths(HEADLINE, a.n)), variants={})
        L = [f'# Re-solves of the headline price on {a.n:,} evaluation persons (paired, mean +- chunk SE per 100,000)', '',
             '| arm | colos | CRC deaths (SE) | d deaths vs headline (person SE) | d colos vs headline | d deaths vs 10-yearly |',
             '|---|---|---|---|---|---|']
        for tag in ARMS:
            if not all(os.path.exists(p) for p in paths(tag, a.n)):
                print('missing chunks:', tag); continue
            V = load(tag, a.n)
            r = aggregate(paths(tag, a.n))
            vh = {k: paired(V, H, k) for k in ('colos', 'death', 'dx', 'ly')}
            vq = {k: paired(V, Q, k) for k in ('colos', 'death', 'dx', 'ly')}
            hc = [d['summary'].get('hook_counters', {}) for d in V.values()]
            out['variants'][tag] = dict(aggregate=r, vs_headline=vh, vs_q10y=vq,
                                        hook_counters={k: int(sum(c.get(k, 0) for c in hc)) for k in set().union(*[set(c) for c in hc])})
            L.append(f"| {tag} | {r['colos_per_person']:.3f} | {r['crc_death_per_100k']:.1f} ({r['crc_death_se']:.1f}) | "
                     f"{vh['death']['mean']:+.1f} +- {vh['death']['se_chunk']:.1f} ({vh['death']['se_person']:.1f}) | "
                     f"{vh['colos']['mean']:+.3f} | {vq['death']['mean']:+.1f} +- {vq['death']['se_chunk']:.1f} |")
        path = os.path.join(RES, f'extra_robustness_variants_n{a.n}.json')
        with open(path, 'w') as f:
            json.dump(out, f, indent=1)
        with open(path.replace('.json', '.md'), 'w') as f:
            f.write('\n'.join(L) + '\n')
        print('\n'.join(L)); print('saved', path)


if __name__ == '__main__':
    main()
