"""Like-for-like comparison of adaptive policies with the current US programme
under an upper age limit.

The US-programme arm (dp.hooks.USMSTF2020SurveillanceHook, `us_q10y_surv`)
stops *screening* at 75 but keeps performing USMSTF-2020 *surveillance*
colonoscopies up to the decision horizon (80). The age-75 adaptive policy of
the manuscript (MOMDP re-solved with age_max = 75) performs no colonoscopy of
any kind after 75, so the two were not held to the same age rule. This script
puts both programmes under the same rule, in two ways:

  design a75 : no colonoscopy after 75 in either arm
               adaptive  = MOMDP with age_max = 75             (tag a75)
               comparator = US programme with age_max = 75     (us_q10y_surv_to75)
  design s75 : screening to 75, surveillance to 80 in both arms
               adaptive  = MOMDP in which, at 76-80, a colonoscopy is available
                           only when the last colonoscopy found an adenoma
                           (ReducedPOMDP(surv_only_after=75))  (tag s75)
               comparator = the US programme as published      (us_q10y_surv)

The adaptive rule of design s75 is slightly stricter than the comparator's:
the US arm also examines, after 75, a person whose last examination was normal
or showed 1-2 small adenomas if the one before it was high-risk (the 5-year
follow-up of USMSTF-2020), which the MOMDP's memory (years since the last
colonoscopy, last finding) cannot express.

python -m dp.age75_arms --solve --design a75 --lams 0.001 0.00105 --cap 600 --rounds 6 --rollouts 150
python -m dp.age75_arms --run --arms us_q10y_surv,us_q10y_surv_to75 --n 1000000 --workers 10
python -m dp.age75_arms --run --policy a75:0.001:600 --n 1000000 --workers 10
python -m dp.age75_arms --analyse --n 1000000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .common import RES
from .engine_runner import run_arm, arm_dir, load_chunk, job_list

POL_DIR = os.path.join(RES, 'policies')
KERNELS = os.path.join(RES, 'kernels_c6b.npz')
DESIGNS = {
    'a75': dict(age_max=75, surv_only_after=None),     # no colonoscopy after 75
    's75': dict(age_max=80, surv_only_after=75),       # screening to 75, surveillance to 80
}
# engine colonoscopies per person / mean of the two sexes' in-model colonoscopies,
# from the three cap-1500 policies of the manuscript (0.966, 0.968, 0.963)
ENGINE_PER_MODEL_COLOS = 0.966

FIXED_ARMS = {
    'us_q10y_surv': dict(kind='fixed_usmstf', start=45, end=75, interval=10, int_1_2=7, int_3_4=3),
    'us_q10y_surv_to75': dict(kind='fixed_usmstf', start=45, end=75, interval=10, int_1_2=7, int_3_4=3, age_max=75),
    'us_q10y_surv_long': dict(kind='fixed_usmstf', start=45, end=75, interval=10, int_1_2=10, int_3_4=5),
    'us_q10y_surv_long_to75': dict(kind='fixed_usmstf', start=45, end=75, interval=10, int_1_2=10, int_3_4=5,
                                   age_max=75),
    'dp_death_lam0.001189_surv': dict(kind='policy',
                                      policy_male=os.path.join(POL_DIR, 'c6bhi2_death_lam0.001189_sex1.npz'),
                                      policy_female=os.path.join(POL_DIR, 'c6bhi2_death_lam0.001189_sex2.npz'),
                                      observed_class=False),
}


def pol_tag(design, cap):
    return f'{design}c{cap}'


def pol_path(design, lam, sex, cap):
    return os.path.join(POL_DIR, f'{pol_tag(design, cap)}_death_lam{lam:.6g}_sex{sex}.npz')


def arm_tag(design, lam, cap):
    return f'dp_{pol_tag(design, cap)}_death_lam{lam:.6g}'


def policy_arm(design, lam, cap):
    return dict(kind='policy', policy_male=pol_path(design, lam, 1, cap),
                policy_female=pol_path(design, lam, 2, cap), observed_class=False)


def _solve_one(job):
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    from .solver import solve_policy, load_policy
    design, lam, sex, cap = job['design'], job['lam'], job['sex'], job['cap']
    out = pol_path(design, lam, sex, cap)
    if os.path.exists(out) and not job.get('force'):
        p = load_policy(out)
        return dict(design=design, lam=lam, sex=sex, cap=cap, path=out, **p.meta['eval'], gap=p.meta.get('gap'),
                    solve_sec=p.meta.get('solve_sec'), cached=True)
    t0 = time.time()
    pol = solve_policy(sex, KERNELS, weights=dict(death=1.0), lam=lam, cap=cap, rounds=job['rounds'],
                       rollouts=job['rollouts'], verbose=False, **DESIGNS[design])
    pol.meta['solve_sec'] = time.time() - t0
    pol.save(out)
    return dict(design=design, lam=lam, sex=sex, cap=cap, path=out, **pol.meta['eval'], gap=pol.meta['gap'],
                solve_sec=pol.meta['solve_sec'])


def solve(design, lams, cap, rounds, rollouts, workers):
    os.makedirs(POL_DIR, exist_ok=True)
    jobs = [dict(design=design, lam=float(l), sex=s, cap=cap, rounds=rounds, rollouts=rollouts)
            for l in lams for s in (1, 2)]
    res = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(_solve_one, j) for j in jobs]):
            r = f.result(); res.append(r)
            print(f'  {design} cap{cap} lam={r["lam"]:.6g} sex={r["sex"]} colos={r["colos"]:.3f} '
                  f'death={r["death"] * 1e5:.1f} ({time.time() - t0:.0f}s)', flush=True)
    res.sort(key=lambda r: (r['lam'], r['sex']))
    out = os.path.join(RES, f'sweep_{pol_tag(design, cap)}_death.json')
    prior = json.load(open(out))['rows'] if os.path.exists(out) else []
    have = {(r['lam'], r['sex']) for r in res}
    rows = sorted([r for r in prior if (r['lam'], r['sex']) not in have] + res, key=lambda r: (r['lam'], r['sex']))
    for r in rows:
        r['path'] = os.path.relpath(r['path'], os.path.dirname(RES) + os.sep + '..').replace(os.sep, '/')
    with open(out, 'w') as f:
        json.dump(dict(kernels='results/dp/kernels_c6b.npz', objective='death', design=design,
                       **{k: v for k, v in DESIGNS[design].items()}, cap=cap, rounds=rounds, rollouts=rollouts,
                       rows=rows), f, indent=1)
    print('saved', out)
    by = {}
    for r in rows:
        by.setdefault(r['lam'], {})[r['sex']] = r
    for lam, d in sorted(by.items()):
        if 1 in d and 2 in d:
            mc = (d[1]['colos'] + d[2]['colos']) / 2
            print(f'  lam {lam:.6g}: in-model colos men {d[1]["colos"]:.3f} women {d[2]["colos"]:.3f} '
                  f'-> engine about {ENGINE_PER_MODEL_COLOS * mc:.3f}; in-model deaths '
                  f'{(d[1]["death"] + d[2]["death"]) / 2 * 1e5:.1f}')
    return rows


# ---------------------------------------------------------------------- analysis
def chunk_paths(tag, n_chunks=20):
    """Existing chunk files of an arm on the default evaluation seeds, in
    dp.engine_runner.job_list order (deterministic; no directory glob)."""
    return [j['out_path'] for j in job_list({}, tag, n_chunks * 50_000, 50_000) if os.path.exists(j['out_path'])]


def per_chunk(d):
    dy = d['death_year'].astype(int)
    n = len(dy)
    death = d['crc_death'] & (dy >= 40)
    r = dict(seed=d['summary']['seed'], n=n,
             death=death.sum() / n * 1e5,
             death_lt70=(death & (dy < 70)).sum() / n * 1e5,
             death_70_79=(death & (dy >= 70) & (dy < 80)).sum() / n * 1e5,
             death_lt80=(death & (dy < 80)).sum() / n * 1e5,
             death_ge80=(death & (dy >= 80)).sum() / n * 1e5,
             comp=(d['comp_death'] & (dy >= 40)).sum() / n * 1e5,
             dx=d['diagnosed'].sum() / n * 1e5,
             colos=d['n_policy_colo'].sum() / n,
             ly=np.maximum(dy - 1 - 40, 0).sum() / n * 1e3)
    if 'log_y' in d:
        y = d['log_y'].astype(int)
        r['colos_le75'] = (y <= 75).sum() / n
        r['colos_76_80'] = (y > 75).sum() / n
        if 'log_kind' in d:
            k = d['log_kind'].astype(int)
            r['surv_colos'] = (k == 1).sum() / n
            r['surv_colos_76_80'] = ((k == 1) & (y > 75)).sum() / n
            r['screen_colos_76_80'] = ((k == 0) & (y > 75)).sum() / n
    return r


KEYS = ('colos', 'death', 'death_lt70', 'death_70_79', 'death_lt80', 'death_ge80', 'dx', 'comp', 'ly',
        'colos_le75', 'colos_76_80', 'surv_colos', 'surv_colos_76_80', 'screen_colos_76_80')


def mean_se(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float('nan'))


def paired(rows_a, rows_b, key):
    A = {r['seed']: r[key] for r in rows_a if key in r}; B = {r['seed']: r[key] for r in rows_b if key in r}
    seeds = sorted(set(A) & set(B))
    if not seeds:
        return None
    return dict(**mean_se([A[s] - B[s] for s in seeds]), n_chunks=len(seeds))


def mixture(rows_lo, rows_hi, rows_ref):
    """Volume-matched randomised mixture of two policies: a share w of persons
    follows the lower-volume policy and 1 - w the higher-volume one, with w set
    so that the mixture's pooled colonoscopy volume equals the reference arm's.
    Expected outcomes of such a programme are the same convex combination of the
    two arms' outcomes, so the per-chunk rows are combined with the fixed w."""
    c = lambda rows: float(np.mean([r['colos'] for r in rows]))
    lo, hi, ref = c(rows_lo), c(rows_hi), c(rows_ref)
    w = (hi - ref) / (hi - lo)
    L = {r['seed']: r for r in rows_lo}; H = {r['seed']: r for r in rows_hi}
    out = []
    for s in sorted(set(L) & set(H)):
        out.append(dict(seed=s, n=L[s]['n'], **{k: w * L[s][k] + (1 - w) * H[s][k]
                                                 for k in KEYS if k in L[s] and k in H[s]}))
    return w, out


def analyse(n_total, contrasts, out_name, mixes=()):
    n_chunks = n_total // 50_000
    tags = sorted({t for c in contrasts for t in c} | {t for m in mixes for t in m})
    rows = {}
    for t in tags:
        r = [per_chunk(load_chunk(p)) for p in chunk_paths(t, n_chunks)]
        if len(r) == n_chunks:
            rows[t] = r
        else:
            print(f'  (arm {t}: {len(r)}/{n_chunks} chunks, skipped)')
    agg = {t: {k: mean_se([x[k] for x in r]) for k in KEYS if k in r[0]} for t, r in rows.items()}
    con = {}
    for a, b in contrasts:
        if a in rows and b in rows:
            con[f'{a} - {b}'] = {k: paired(rows[a], rows[b], k) for k in KEYS if k in rows[a][0] and k in rows[b][0]}
    mix = {}
    for lo, hi, ref in mixes:
        if lo in rows and hi in rows and ref in rows:
            w, mr = mixture(rows[lo], rows[hi], rows[ref])
            name = f'mix[{w:.3f} x {lo} + {1 - w:.3f} x {hi}]'
            agg[name] = {k: mean_se([x[k] for x in mr]) for k in KEYS if k in mr[0]}
            con[f'{name} - {ref}'] = {k: paired(mr, rows[ref], k) for k in KEYS if k in mr[0] and k in rows[ref][0]}
            mix[name] = dict(lo=lo, hi=hi, ref=ref, w_lo=w, extrapolated=bool(w < 0 or w > 1))
    out = dict(n=n_total, n_chunks=n_chunks, aggregate=agg, contrasts=con, mixtures=mix)
    path = os.path.join(RES, out_name)
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    L = [f'# Adaptive policies and the US programme under the same upper age rule (engine, n = {n_total:,} per arm, paired seeds)', '',
         '| arm | colos/person | at <=75 | at 76-80 | CRC deaths /100k (SE) | deaths <80 | deaths >=80 | CRC dx /100k (SE) | LY/1000 from 40 |',
         '|---|---|---|---|---|---|---|---|---|']
    f3 = lambda a, k: f"{a[k]['mean']:.3f}" if k in a else ''
    for t, a in agg.items():
        L.append(f"| {t} | {a['colos']['mean']:.3f} | {f3(a, 'colos_le75')} | {f3(a, 'colos_76_80')} | "
                 f"{a['death']['mean']:.1f} ({a['death']['se']:.1f}) | {a['death_lt80']['mean']:.1f} | "
                 f"{a['death_ge80']['mean']:.1f} | {a['dx']['mean']:.1f} ({a['dx']['se']:.1f}) | {a['ly']['mean']:.1f} |")
    L += ['', '## Paired contrasts (arm - reference; mean +- SE over chunk pairs)', '',
          '| contrast | d colos | d CRC deaths | d deaths <80 | d deaths >=80 | d CRC dx | d comp deaths | d LY /1000 |',
          '|---|---|---|---|---|---|---|---|']
    pm = lambda v, k, d=1: f"{v[k]['mean']:+.{d}f} +- {v[k]['se']:.{d}f}"
    for k, v in con.items():
        L.append(f"| {k} | {v['colos']['mean']:+.3f} | {pm(v, 'death')} | {pm(v, 'death_lt80')} | {pm(v, 'death_ge80')} | "
                 f"{pm(v, 'dx')} | {pm(v, 'comp')} | {pm(v, 'ly')} |")
    md = path.replace('.json', '.md')
    with open(md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('saved', path, md)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--solve', action='store_true')
    ap.add_argument('--design', choices=list(DESIGNS))
    ap.add_argument('--lams', type=float, nargs='*')
    ap.add_argument('--cap', type=int, default=600)
    ap.add_argument('--rounds', type=int, default=6)
    ap.add_argument('--rollouts', type=int, default=150)
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--arms', default='', help='comma-separated FIXED_ARMS tags')
    ap.add_argument('--policy', nargs='*', default=[], help='design:lam:cap adaptive arms, e.g. a75:0.001:600')
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--contrasts', nargs='*', default=[], help='armA::armB pairs')
    ap.add_argument('--mix', nargs='*', default=[], help='armLo::armHi::ref volume-matched mixtures')
    ap.add_argument('--n', type=int, default=1_000_000)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.solve:
        solve(a.design, a.lams, a.cap, a.rounds, a.rollouts, a.workers)
    if a.run:
        for tag in [t for t in a.arms.split(',') if t]:
            print(f'== arm {tag}: {FIXED_ARMS[tag]}', flush=True)
            run_arm(FIXED_ARMS[tag], tag, a.n, chunk=50_000, workers=a.workers)
        for spec in a.policy:
            design, lam, cap = spec.split(':'); lam = float(lam); cap = int(cap)
            tag = arm_tag(design, lam, cap)
            print(f'== arm {tag}', flush=True)
            run_arm(policy_arm(design, lam, cap), tag, a.n, chunk=50_000, workers=a.workers)
    if a.analyse:
        analyse(a.n, [tuple(c.split('::')) for c in a.contrasts], a.out or f'eval_age75_us_n{a.n}.json',
                mixes=[tuple(m.split('::')) for m in a.mix])


if __name__ == '__main__':
    main()
