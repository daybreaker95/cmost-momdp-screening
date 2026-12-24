"""Age-at-diagnosis decomposition of the matched-volume contrast of Table 5b.

The 10-yearly + surveillance programme and the adaptive policy solved for its
volume (c6bhi2, lambda 0.001189) reach a similar number of CRC diagnoses but
the policy has ~60 fewer CRC deaths per 100 000. This script explains the
difference by re-running both arms (plus the three-tier rule) on the first
200 000 paired persons of the headline seeds with the per-year action
recorder kept, so that every diagnosed cancer can be classed as
screen-detected (a programme colonoscopy in its diagnosis year) or
symptomatic, and decomposes the paired death difference over
detection mode x age-at-diagnosis cells:

    d deaths = sum_g dn_g * CF_g(reference) + sum_g n_g(policy) * dCF_g

(composition term: more or fewer cancers in cell g at the reference arm's
case fatality; within-cell term: a different case fatality in the cell).
It also reports programme colonoscopies per person by age band.

python -m dp.dx_age_decomposition --run --n 200000 --workers 4
python -m dp.dx_age_decomposition --analyse --n 200000
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from .common import RES
from .engine_runner import run_arm, arm_dir, load_chunk, job_list

ARMS = {
    'q10y_surv_act': dict(kind='fixed_surv', mode='rolling', start=50, end=70, interval=10),
    'rule_52_10_5_3_3_act': dict(kind='rule', start=52, intervals=(10, 5, 3, 3)),
    'dp_death_lam0.001189_act': dict(kind='policy',
                                     policy_male=os.path.join(RES, 'policies', 'c6bhi2_death_lam0.001189_sex1.npz'),
                                     policy_female=os.path.join(RES, 'policies', 'c6bhi2_death_lam0.001189_sex2.npz'),
                                     observed_class=False),
}
REF = 'q10y_surv_act'
AGE_DX = [(0, 60, '<60'), (60, 70, '60-69'), (70, 80, '70-79'), (80, 101, '>=80')]
AGE_COLO = [(40, 50, '41-50'), (50, 60, '51-60'), (60, 70, '61-70'), (70, 80, '71-80')]   # act row r = age r+1


def chunk_paths(tag, n_chunks):
    """Existing chunk files of an arm on the default evaluation seeds, in
    dp.engine_runner.job_list order (deterministic; no directory glob)."""
    return [j['out_path'] for j in job_list({}, tag, n_chunks * 50_000, 50_000) if os.path.exists(j['out_path'])]


def person_table(d):
    """Per-person arrays of one chunk; detection mode from the action recorder."""
    dx = d['diagnosed']; dy = d['dx_year'].astype(int); st = d['dx_stage'].astype(int) - 6   # stage I..IV = 1..4
    act = d['act']
    n = len(dx); idx = np.arange(n)
    screen = np.zeros(n, bool)
    screen[dx] = act[dy[dx] - 1, idx[dx]] > 0
    death = d['crc_death'] & (d['death_year'].astype(int) >= 40)
    return dict(n=n, dx=dx, dy=dy, st=st, screen=screen, death=death, ncolo=d['n_policy_colo'].astype(int),
                colos_by_age={lab: float(act[lo:hi].sum() / n) for lo, hi, lab in AGE_COLO},
                summary=d['summary'])


def cells(T):
    """Pooled (dx, deaths) per 100k over mode x age-at-dx cells, plus arm totals."""
    n = sum(t['n'] for t in T)
    cat = lambda k: np.concatenate([t[k] for t in T])
    dx, dy, st, scr, death = cat('dx'), cat('dy'), cat('st'), cat('screen'), cat('death')
    out = {}
    for mode, m in (('screen', dx & scr), ('symptomatic', dx & ~scr)):
        for lo, hi, lab in AGE_DX:
            mm = m & (dy >= lo) & (dy < hi)
            out[(mode, lab)] = (mm.sum() / n * 1e5, (death & mm).sum() / n * 1e5)
    tot = dict(n=n, colos=float(cat('ncolo').sum() / n), dx=dx.sum() / n * 1e5, deaths=death.sum() / n * 1e5,
               screen_dx=(dx & scr).sum() / n * 1e5, symptomatic_dx=(dx & ~scr).sum() / n * 1e5,
               screen_deaths=(death & dx & scr).sum() / n * 1e5, symptomatic_deaths=(death & dx & ~scr).sum() / n * 1e5,
               summary_screen_detected=sum(t['summary']['screen_detected'] for t in T) / n * 1e5,
               screen_stage_dist=[float((dx & scr & (st == k)).sum() / max((dx & scr).sum(), 1)) for k in (1, 2, 3, 4)],
               symptomatic_stage_dist=[float((dx & ~scr & (st == k)).sum() / max((dx & ~scr).sum(), 1)) for k in (1, 2, 3, 4)],
               colos_by_age={lab: float(sum(t['colos_by_age'][lab] * t['n'] for t in T) / n) for _, _, lab in AGE_COLO})
    return out, tot


def analyse(n_total, out_path):
    n_chunks = n_total // 50_000
    T = {tag: [person_table(load_chunk(p)) for p in chunk_paths(tag, n_chunks)] for tag in ARMS}
    # contrasts pair chunks by position, so only complete arms (all n_chunks evaluation seeds) are used
    for k, v in T.items():
        if v and len(v) != n_chunks:
            print(f'  (arm {k}: {len(v)}/{n_chunks} chunks, skipped)')
    T = {k: v for k, v in T.items() if len(v) == n_chunks}
    C = {tag: cells(t) for tag, t in T.items()}
    res = dict(n=n_total, arms={}, contrasts={})
    for tag, (c, tot) in C.items():
        res['arms'][tag] = dict(tot, cells={f'{m}|{a}': dict(dx=v[0], deaths=v[1], cf=v[1] / v[0] if v[0] else None)
                                            for (m, a), v in c.items()})
    cref, _ = C[REF]
    Tref = T[REF]
    for tag, (c, tot) in C.items():
        if tag == REF:
            continue
        # paired SE over chunks
        d = np.array([[t['death'].sum() / t['n'] * 1e5 - r['death'].sum() / r['n'] * 1e5,
                       t['dx'].sum() / t['n'] * 1e5 - r['dx'].sum() / r['n'] * 1e5,
                       t['ncolo'].sum() / t['n'] - r['ncolo'].sum() / r['n']] for t, r in zip(T[tag], Tref)])
        se = lambda j: float(d[:, j].std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float('nan')
        rows = {}
        comp_tot = within_tot = 0.0
        for key in c:
            na, da = c[key]; nb, db = cref[key]
            cfa = da / na if na else 0.0
            cfb = db / nb if nb else 0.0
            comp = (na - nb) * cfb
            within = na * (cfa - cfb)
            comp_tot += comp; within_tot += within
            rows[f'{key[0]}|{key[1]}'] = dict(d_dx=na - nb, composition=comp, within=within, d_deaths=da - db,
                                              cf_policy=cfa, cf_ref=cfb)
        res['contrasts'][f'{tag} - {REF}'] = dict(
            d_deaths=float(d[:, 0].mean()), d_deaths_se=se(0), d_dx=float(d[:, 1].mean()), d_dx_se=se(1),
            d_colos=float(d[:, 2].mean()), composition=comp_tot, within=within_tot, cells=rows)
    with open(out_path, 'w') as f:
        json.dump(res, f, indent=1)
    # markdown
    tags = list(C)
    L = [f'# Age-at-diagnosis decomposition of the matched-volume contrast (engine, n = {n_total:,} per arm, paired seeds)', '',
         '## Arms', '',
         '| arm | colos/person | ' + ' | '.join(f'colos {lab}' for _, _, lab in AGE_COLO) +
         ' | CRC dx /100k | CRC deaths /100k | screen-detected dx | symptomatic dx | screen-detected CF | symptomatic CF |',
         '|---|---|' + '---|' * len(AGE_COLO) + '---|---|---|---|---|---|']
    for tag in tags:
        t = res['arms'][tag]
        L.append(f"| {tag} | {t['colos']:.3f} | " + ' | '.join(f"{t['colos_by_age'][lab]:.3f}" for _, _, lab in AGE_COLO) +
                 f" | {t['dx']:.1f} | {t['deaths']:.1f} | {t['screen_dx']:.1f} | {t['symptomatic_dx']:.1f} | "
                 f"{t['screen_deaths'] / t['screen_dx']:.3f} | {t['symptomatic_deaths'] / t['symptomatic_dx']:.3f} |")
    L += ['', '## Diagnoses / CRC deaths per 100k (case fatality) by detection mode and age at diagnosis', '',
          '| cell | ' + ' | '.join(tags) + ' |', '|---|' + '---|' * len(tags)]
    for mode in ('screen', 'symptomatic'):
        for _, _, lab in AGE_DX:
            k = f'{mode}|{lab}'
            L.append(f'| {k} | ' + ' | '.join(
                f"{res['arms'][t]['cells'][k]['dx']:.0f} / {res['arms'][t]['cells'][k]['deaths']:.0f} "
                f"({(res['arms'][t]['cells'][k]['cf'] or 0):.3f})" for t in tags) + ' |')
    for name, con in res['contrasts'].items():
        L += ['', f'## Paired contrast {name}', '',
              f"d CRC deaths {con['d_deaths']:+.1f} +- {con['d_deaths_se']:.1f} /100k; "
              f"d CRC dx {con['d_dx']:+.1f} +- {con['d_dx_se']:.1f}; d colonoscopies {con['d_colos']:+.3f} per person", '',
              f"composition term (d n x reference CF): {con['composition']:+.1f}; within-cell CF term: {con['within']:+.1f}", '',
              '| cell | d dx /100k | composition | within-cell | d deaths /100k |', '|---|---|---|---|---|']
        for k, r in con['cells'].items():
            L.append(f"| {k} | {r['d_dx']:+.1f} | {r['composition']:+.1f} | {r['within']:+.1f} | {r['d_deaths']:+.1f} |")
    md = out_path.replace('.json', '.md')
    with open(md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('saved', out_path, md)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--n', type=int, default=200_000)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if a.run:
        for tag, arm in ARMS.items():
            print(f'== arm {tag}: {arm}', flush=True)
            run_arm(arm, tag, a.n, chunk=50_000, workers=a.workers, keep_actions=True)
    if a.analyse or not a.run:
        analyse(a.n, os.path.join(RES, f'dx_age_decomposition_n{a.n}.json'))


if __name__ == '__main__':
    main()
