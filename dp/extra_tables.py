"""Smaller analyses of the paper.

  --by-sex      Supplementary Table S18 and the Section 6.6 sentence ("against
                10-yearly screening the policy had 124.5 +- 18.4 fewer deaths per
                100,000 in men and 111.8 +- 19.6 in women ... 2.54 vs 2.04"):
                per sex (engine 'sex' array: 1 = male, 2 = female), colonoscopies
                per person, CRC deaths per 100,000 within sex and the chunk-paired
                within-sex contrast adaptive (lambda = 0.001561) minus arm.
                -> results/dp/extra_by_sex_n<N>.json
  --lifeyear    Supplementary Table S23 and the Section 6.7 paragraph "Finally,
                policies solved for the life-year objective ...": in-model forecast
                (exact evaluation, sexes pooled 50/50) versus engine (n = 200,000,
                4 chunk pairs) for every lambda of the life-year sweep, relative to
                10-yearly screening; headline row (in-model: cap-600 solve at the
                same price, engine: cap-1500 headline arm at n = 1,000,000); the
                footnote (10-yearly vs no screening, in-model and engine, all
                persons and persons alive and undiagnosed at the age-40 decision).
                -> results/dp/extra_lifeyear_objective.json
  --age75       Table 5B / Section 6.5: the MOMDP re-solved with decisions ending at
                75 (dp.age75_arms design 'a75') at lambda = 0.001561 and a given
                cap, against 10-yearly, best fixed 54/64/74 and the unrestricted
                headline policy; the lambda = 0.00069 vs 5-yearly life-year
                contrast quoted in the text.
                -> results/dp/extra_age75_headline_n<N>.json (one entry per cap)
  --robustness  Supplementary Table S13 footnote: the rollout-seed-1 re-solve of
                dp.robustness (policy tag c6bhi_rob_seed1, arm tag
                rob_seed1_lam0.001561) extended to n = 1,000,000 and paired with the
                headline arm and with 10-yearly screening.
                -> results/dp/extra_robustness_seed1_n<N>.json
  --contrasts   Ad hoc paired contrasts quoted without a script:
                (a) score-stratified fixed programme and every score-ladder arm
                    minus the adaptive policy without a score (Section 6.7 "31 +- 12
                    more deaths"; Supplementary Table S15);
                (b) adherence: adaptive minus fixed 10-yearly with annual recall at
                    each attendance probability, person-level paired SE
                    (Supplementary Table S8 caption; Section 6.7 "975 vs 1023;
                    -49 +- 30"), n = 200,000;
                (c) the paired chunk bootstrap under Supplementary Table S11 (deaths
                    averted per colonoscopy vs no screening, adaptive relative to
                    10-yearly);
                (d) complication deaths per 100,000 (with the other Table 2 columns)
                    for every Table 2 / Table S17 arm;
                (e) the headline contrasts with a pipeline SD of 12 added in
                    quadrature (Section 6.7), for convenience.
                -> results/dp/extra_contrasts.json
  Every run of any section re-renders results/dp/extra_tables.md from whichever of
  the five JSON files exist.

All engine arms are read on the evaluation seeds (engine_runner.chunk_seeds,
disjoint from the estimation cohorts); chunk paths come from
engine_runner.job_list, never from a directory listing. Statistics: chunk-paired
mean +- SE over chunk pairs (ddof = 1) with a t interval; where stated, the
person-level paired SE (the arms contain the same persons in the same order).

--check-old-seeds (with --age75 or --robustness) runs/compares the arm on the
seeds of the estimation cohorts (results/dp/runs/oldseed_check/...) only to
confirm that this re-implementation reproduces the value first reported on those
seeds (for --age75: which cap gives the reported 2.308 colonoscopies / 956.0
deaths). Nothing from that directory enters a result file.

python -m dp.age75_arms --solve --design a75 --lams 0.001561 --cap 1500 --rounds 4 --rollouts 300 --workers 2
python -m dp.extra_tables --age75 --check-old-seeds --run --cap 1500 --n 1000000 --workers 6
python -m dp.extra_tables --age75 --run --analyse --cap 1500 --n 1000000 --workers 6
python -m dp.extra_tables --robustness --run --analyse --n 1000000 --workers 6
python -m dp.extra_tables --by-sex --lifeyear --contrasts
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy import stats

from .common import RES, MAP18_TO_CLIN
from .engine_runner import (job_list, load_chunk, run_jobs, chunk_seeds, estimation_chunk_seeds,
                            assert_eval_seeds_disjoint)

CHUNK = 50_000
OUT_DIR = RES          # where the result JSON / markdown go (smoke tests redirect it)
POL = os.path.join(RES, 'policies')
KERNELS = os.path.join(RES, 'kernels_c6b.npz')
ADAPT = 'dp_death_lam0.001561_q10y'
HEAD_LAM = 0.001561
BF10 = 'bestfixed_q10y_54_64_74'
BF5 = 'bestfixed_q5y_48_54_60_66_72_78'
SCALE = dict(death=1e5, comp=1e5, dx=1e5, colos=1.0, ly=1e3)
KEYS = ('colos', 'death', 'dx', 'comp', 'ly')
LABEL = {
    'none': 'No screening', 'q10y': 'Fixed 10-yearly (50/60/70)', 'q5y': 'Fixed 5-yearly (50-75)',
    BF10: 'Best fixed 54/64/74', BF5: 'Best fixed 48-78 (6-yearly)', ADAPT: 'Adaptive, lambda = 0.001561',
    'dp_death_lam0.00069_q5y': 'Adaptive, lambda = 0.00069', 'q10y_surv': '10-yearly + CMOST surveillance',
    'dp_death_lam0.001189_surv': 'Adaptive, lambda = 0.001189', 'us_q10y_surv': 'US programme + USMSTF-2020 (short)',
    'us_q10y_surv_long': 'US programme + USMSTF-2020 (long)', 'us_q10y': 'US programme, screening only',
    'dp_death_lam0.00107_us': 'Adaptive, lambda = 0.00107', 'dp_death_lam0.00101_us': 'Adaptive, lambda = 0.00101',
    'rule_52_10_5_3_3': 'Three-tier rule (52; 10/5/3/3)', 'dp_death_lam0.001561_obsclass': 'Adaptive + observed class',
}

OUT = dict(by_sex='extra_by_sex_n{n}.json', lifeyear='extra_lifeyear_objective.json',
           age75='extra_age75_headline_n{n}.json', robustness='extra_robustness_seed1_n{n}.json',
           contrasts='extra_contrasts.json')

# values first reported on the estimation-seed persons; --check-old-seeds only
REPORTED_OLD_SEEDS = {
    'age75': dict(colos=2.308, deaths=956.0),          # Table 5B, "Adaptive, decisions to 75", n = 1,000,000
    'robustness': dict(colos=2.288, deaths=903.8),     # Table S13 footnote, n = 1,000,000
}
# Supplementary Table S23 as committed (in-model columns), used by --lifeyear to
# confirm the reconstruction of the in-model columns: lam -> (colos, dLY/1000, dDeaths/100k)
REPORTED_S23_IN_MODEL = {
    0.006: (12.96, -11.9, -556), 0.00788: (12.25, 2.5, -545), 0.01034: (9.82, 40.2, -500),
    0.01358: (9.56, 68.6, -487), 0.01783: (7.97, 121.0, -435), 0.02342: (6.90, 166.5, -395),
    0.03075: (4.84, 208.1, -312), 0.04037: (4.23, 239.6, -272), 0.05301: (3.34, 222.1, -209),
    0.0696: (2.65, 201.8, -85), 0.09139: (1.67, 129.4, 169), 0.12: (0.72, 32.2, 464),
    'headline': (2.36, 64.4, -159),
}


# ----------------------------------------------------------------------------- chunk access
def chunk_paths(tag, n_total, old=False):
    """Deterministic chunk paths of an arm (evaluation seeds unless old=True)."""
    n_chunks = int(np.ceil(n_total / CHUNK))
    if old:
        seeds = estimation_chunk_seeds(n_chunks)
        tag = 'oldseed_check/' + tag
    else:
        seeds = chunk_seeds(n_chunks)
        assert_eval_seeds_disjoint(seeds)
    return [j['out_path'] for j in job_list({}, tag, n_total, CHUNK, seeds=seeds)]


def compact(d):
    dy = d['death_year'].astype(int)
    return dict(seed=int(d['summary']['seed']), n=len(dy),
                death=(d['crc_death'] & (dy >= 40)), comp=(d['comp_death'] & (dy >= 40)),
                dx=d['diagnosed'].astype(bool), colos=d['n_policy_colo'].astype(np.int32),
                ly=np.maximum(dy - 1 - 40, 0).astype(np.int32), sex=d['sex'].astype(np.int8),
                risk=d['risk'], counters=d['summary'].get('hook_counters') or {})


_CACHE = {}


def load_arm(tag, n_total, old=False):
    """{seed: compact chunk} of an arm, or None if any chunk is missing."""
    key = (tag, n_total, old)
    if key in _CACHE:
        return _CACHE[key]
    paths = chunk_paths(tag, n_total, old)
    if not all(os.path.exists(p) for p in paths):
        n_have = sum(os.path.exists(p) for p in paths)
        print(f'  [missing] {tag}: {n_have}/{len(paths)} chunks', flush=True)
        return None
    out = {}
    for p in paths:
        c = compact(load_chunk(p))
        out[c['seed']] = c
    _CACHE[key] = out
    return out


def load_arms(tags, n_total, missing):
    A = {}
    for t in tags:
        a = load_arm(t, n_total)
        if a is None:
            missing.append(f'{t} (n={n_total})')
        else:
            A[t] = a
    return A


# ----------------------------------------------------------------------------- statistics
def _rate(c, key, m=None):
    v = c[key] if m is None else c[key][m]
    return float(v.sum()) / len(v) * SCALE[key]


def _mask(c, sex):
    return None if sex is None else (c['sex'] == sex)


def mean_se(v):
    v = np.asarray(v, float)
    k = len(v)
    se = float(v.std(ddof=1) / np.sqrt(k)) if k > 1 else float('nan')
    tc = stats.t.ppf(0.975, k - 1) if k > 1 else float('nan')
    return dict(mean=float(v.mean()), se=se, n_chunks=k, ci95_t=[float(v.mean() - tc * se), float(v.mean() + tc * se)])


def agg(A, sex=None):
    """Pooled rates of one arm (equal-size chunks: pooled = mean of chunk rates when
    sex is None) and the chunk-level SE."""
    seeds = sorted(A)
    out = dict(n=int(sum((A[s]['n'] if sex is None else int((A[s]['sex'] == sex).sum())) for s in seeds)),
               n_chunks=len(seeds))
    for k in KEYS:
        tot = sum(float((A[s][k] if sex is None else A[s][k][A[s]['sex'] == sex]).sum()) for s in seeds)
        out[k] = tot / out['n'] * SCALE[k]
        out[k + '_se'] = mean_se([_rate(A[s], k, _mask(A[s], sex)) for s in seeds])['se']
    return out


def efficiency(r, base):
    dd = base['death'] - r['death']
    dx = base['dx'] - r['dx']
    c = r['colos']
    return dict(deaths_averted_per_100k=dd, dx_averted_per_100k=dx,
                deaths_averted_per_1000_colos=dd / 1e5 * 1e3 / c if c > 0 else float('nan'),
                dx_averted_per_1000_colos=dx / 1e5 * 1e3 / c if c > 0 else float('nan'),
                lyg_per_1000=r['ly'] - base['ly'])


def paired(A, B, key, sex=None):
    """A - B: chunk-paired mean, chunk SE (ddof 1), t(k-1) interval, and the
    person-level paired SE (same persons, same order in both arms)."""
    seeds = sorted(set(A) & set(B))
    dc, pv = [], []
    for s in seeds:
        a, b = A[s], B[s]
        if not np.array_equal(a['sex'], b['sex']) or not np.array_equal(a['risk'], b['risk']):
            raise ValueError(f'chunk {s}: the two arms do not contain the same persons')
        m = _mask(a, sex)
        dc.append(_rate(a, key, m) - _rate(b, key, m))
        va = a[key] if m is None else a[key][m]
        vb = b[key] if m is None else b[key][m]
        pv.append((va.astype(float) - vb.astype(float)) * SCALE[key])
    r = mean_se(dc)
    pv = np.concatenate(pv)
    r['se_person'] = float(pv.std(ddof=1) / np.sqrt(len(pv)))
    r['n_persons'] = int(len(pv))
    r['t'] = float(r['mean'] / r['se']) if r['se'] > 0 else float('inf')
    return r


def paired_all(A, B, sex=None, keys=KEYS):
    return {k: paired(A, B, k, sex) for k in keys}


def pm(d, nd=1):
    return f"{d['mean']:+.{nd}f} +- {d['se']:.{nd}f}" if d else 'n/a'


def save(name, out):
    path = os.path.join(OUT_DIR, name)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, default=float)
    print('saved', path, flush=True)
    return path


# ----------------------------------------------------------------------------- (1) by sex
BY_SEX_ARMS = ['q10y', BF10, 'us_q10y_surv', ADAPT, 'dp_death_lam0.00107_us', 'none']


def analyse_by_sex(n_total):
    missing = []
    A = load_arms(BY_SEX_ARMS, n_total, missing)
    out = dict(n=n_total, sex_coding={'1': 'male', '2': 'female'},
               seeds='evaluation (engine_runner.BASE_SEED + 1000 i)', reference=ADAPT, arms={}, contrasts={},
               missing=missing)
    for t, a in A.items():
        out['arms'][t] = {str(s): agg(a, s) for s in (1, 2)}
        out['arms'][t]['all'] = agg(a)
    if ADAPT in A:
        for t in A:
            if t == ADAPT:
                continue
            out['contrasts'][f'{ADAPT} - {t}'] = {str(s): paired_all(A[ADAPT], A[t], s) for s in (1, 2)}
            out['contrasts'][f'{ADAPT} - {t}']['all'] = paired_all(A[ADAPT], A[t])
    save(OUT['by_sex'].format(n=n_total), out)
    return out


# ----------------------------------------------------------------------------- (2) life-year objective
def _pooled_sweep_rows(path):
    if not os.path.exists(path):
        return {}
    by = {}
    for r in json.load(open(path))['rows']:
        by.setdefault(float(r['lam']), {})[int(r['sex'])] = r
    return {lam: {k: 0.5 * (d[1][k] + d[2][k]) for k in ('death', 'inc', 'ly', 'colos', 'objective')}
            for lam, d in by.items() if 1 in d and 2 in d}


def analyse_lifeyear(n_grid=200_000, n_head=1_000_000):
    from .validate import model_predictions
    pred, _ = model_predictions(KERNELS)
    mq, mn = pred['q10y'], pred['none']
    ly_rows = _pooled_sweep_rows(os.path.join(RES, 'sweep_c6b_ly.json'))
    death_rows = _pooled_sweep_rows(os.path.join(RES, 'sweep_c6b_death.json'))
    missing = []

    def in_model(r):
        return dict(colos=r['colos'], ly=r['ly'], death_per_100k=r['death'] * 1e5, dx_per_100k=r['inc'] * 1e5,
                    d_colos_vs_q10y=r['colos'] - mq['colos'], d_ly_per_1000_vs_q10y=(r['ly'] - mq['ly']) * 1e3,
                    d_death_per_100k_vs_q10y=(r['death'] - mq['death']) * 1e5,
                    d_dx_per_100k_vs_q10y=(r['inc'] - mq['inc']) * 1e5)

    Q4 = load_arm('q10y', n_grid)
    if Q4 is None:
        missing.append(f'q10y (n={n_grid})')
    rows = []
    for lam in sorted(ly_rows):
        tag = f'c6b_ly_lam{lam:.6g}'
        row = dict(lam=lam, arm=tag, in_model=in_model(ly_rows[lam]))
        E = load_arm(tag, n_grid)
        if E is None:
            missing.append(f'{tag} (n={n_grid})')
        elif Q4 is not None:
            row['engine'] = dict(arm=agg(E), q10y=agg(Q4), vs_q10y=paired_all(E, Q4))
        rows.append(row)
    head = dict(lam=HEAD_LAM, arm=ADAPT, in_model_source='sweep_c6b_death.json (cap 600, same price)')
    if HEAD_LAM in death_rows:
        head['in_model'] = in_model(death_rows[HEAD_LAM])
    else:
        missing.append('sweep_c6b_death.json row lambda = 0.001561')
    QH, AH, NH = load_arm('q10y', n_head), load_arm(ADAPT, n_head), load_arm('none', n_head)
    for t, a in (('q10y', QH), (ADAPT, AH), ('none', NH)):
        if a is None:
            missing.append(f'{t} (n={n_head})')
    if QH is not None and AH is not None:
        head['engine'] = dict(n=n_head, arm=agg(AH), q10y=agg(QH), vs_q10y=paired_all(AH, QH))
    # footnote: 10-yearly vs no screening
    foot = dict(in_model=dict(deaths_averted_per_100k=(mn['death'] - mq['death']) * 1e5,
                              dx_averted_per_100k=(mn['inc'] - mq['inc']) * 1e5,
                              ly_gained_per_1000=(mq['ly'] - mn['ly']) * 1e3,
                              q10y=dict(mq), none=dict(mn),
                              note='population: alive and undiagnosed at the age-40 decision, sexes 50/50'))
    if QH is not None and NH is not None:
        p = paired_all(NH, QH)
        foot['engine_all_persons'] = dict(n=n_head, deaths_averted_per_100k=p['death'], dx_averted_per_100k=p['dx'],
                                          ly_gained_per_1000=paired(QH, NH, 'ly'))
    foot['engine_alive_undiagnosed_at_40'] = snapshot_contrast(n_head, missing)
    # the policy at the 10-yearly engine volume (the "202 vs 4.8 +- 24.2" sentence)
    eng = [r for r in rows if 'engine' in r]
    at_vol = None
    if eng:
        r = min(eng, key=lambda r: abs(r['engine']['vs_q10y']['colos']['mean']))
        at_vol = dict(lam=r['lam'], in_model_d_ly_per_1000=r['in_model']['d_ly_per_1000_vs_q10y'],
                      engine_d_colos=r['engine']['vs_q10y']['colos']['mean'], engine_d_ly_per_1000=r['engine']['vs_q10y']['ly'])
    # reconstruction check of the in-model columns against the committed S23
    chk = {}
    for lam, (c, dly, dd) in REPORTED_S23_IN_MODEL.items():
        im = head.get('in_model') if lam == 'headline' else (ly_rows.get(lam) and in_model(ly_rows[lam]))
        if not im:
            continue
        ok = (round(im['colos'], 2) == c and round(im['d_ly_per_1000_vs_q10y'], 1) == dly
              and round(im['d_death_per_100k_vs_q10y']) == dd)
        chk[str(lam)] = dict(reported=[c, dly, dd], now=[im['colos'], im['d_ly_per_1000_vs_q10y'],
                                                         im['d_death_per_100k_vs_q10y']], same=bool(ok))
    out = dict(n_grid=n_grid, n_headline=n_head, frac_female=0.5,
               columns=dict(in_model_colos='pooled in-model colonoscopies/person of the solved policy',
                            in_model_d_ly='(pooled in-model LY - in-model LY of 10-yearly) x 1000',
                            engine_d_colos='chunk-paired arm - q10y colonoscopies/person (first 4 chunks of the standard q10y arm)',
                            engine_d_ly='chunk-paired arm - q10y LY per 1000 from 40, mean +- SE over 4 chunk pairs',
                            in_model_d_death='(pooled in-model CRC deaths - 10-yearly) x 1e5',
                            engine_d_death='chunk-paired arm - q10y CRC deaths per 100k, mean +- SE over 4 chunk pairs'),
               rows=rows, headline=head, footnote=foot, at_q10y_volume=at_vol,
               check_in_model_vs_committed_S23=chk, missing=missing)
    save(OUT['lifeyear'], out)
    bad = [k for k, v in chk.items() if not v['same']]
    print(f"  in-model columns vs committed S23: {len(chk) - len(bad)}/{len(chk)} identical"
          + (f'; differ: {bad}' if bad else ''), flush=True)
    return out


def snapshot_contrast(n_total, missing):
    """No screening minus 10-yearly CRC deaths (and dx) per 100,000 among persons alive
    and undiagnosed at the age-40 decision snapshot. As for Table 1A (dp.paired_tables
    snapshot_masks): the mask MAP18_TO_CLIN[qr[157]] >= 0 is read from the
    quarterly-recorded no-screening arm 'none_qr' (identity with 'none' asserted:
    risk, sex, death_year) and applied person by person to the standard 'none' and
    'q10y' arms (nobody is screened before 50), so the number is the Table 1A one."""
    pm_, pn, pq = (chunk_paths('none_qr', n_total), chunk_paths('none', n_total),
                   chunk_paths('q10y', n_total))
    if not all(os.path.exists(p) for p in pm_ + pn + pq):
        missing.append(f'none_qr / none / q10y (n={n_total}) for the age-40 snapshot mask')
        return None
    dd, dx, Nm, Dn, Dq, Xn, Xq = [], [], 0, 0, 0, 0, 0
    for mq_, a, b in zip(pm_, pn, pq):
        zm = np.load(mq_, allow_pickle=True)
        za, zb = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
        if not (np.array_equal(zm['risk'], za['risk']) and np.array_equal(zm['sex'], za['sex'])
                and np.array_equal(zm['death_year'], za['death_year'])):
            raise ValueError(f'{mq_}: none_qr persons or outcomes differ from the none arm')
        m = MAP18_TO_CLIN[zm['qr'][157]] >= 0
        if not np.array_equal(za['risk'], zb['risk']):
            raise ValueError(f'{a}: none and q10y do not contain the same persons')
        dya, dyb = za['death_year'].astype(int), zb['death_year'].astype(int)
        da = (za['crc_death'] & (dya >= 40))[m]; db = (zb['crc_death'] & (dyb >= 40))[m]
        xa = za['diagnosed'][m]; xb = zb['diagnosed'][m]
        n = int(m.sum())
        dd.append((da.sum() - db.sum()) / n * 1e5); dx.append((xa.sum() - xb.sum()) / n * 1e5)
        Nm += n; Dn += int(da.sum()); Dq += int(db.sum()); Xn += int(xa.sum()); Xq += int(xb.sum())
    return dict(n_masked=Nm, none_death_per_100k=Dn / Nm * 1e5, q10y_death_per_100k=Dq / Nm * 1e5,
                none_dx_per_100k=Xn / Nm * 1e5, q10y_dx_per_100k=Xq / Nm * 1e5,
                deaths_averted_per_100k=mean_se(dd), dx_averted_per_100k=mean_se(dx))


# ----------------------------------------------------------------------------- (3) decisions ending at 75
def a75_tag(cap):
    from .age75_arms import arm_tag
    return arm_tag('a75', HEAD_LAM, cap)


def a75_arm(cap):
    from .age75_arms import policy_arm
    return policy_arm('a75', HEAD_LAM, cap)


def a75_in_model(cap):
    from .age75_arms import ENGINE_PER_MODEL_COLOS
    path = os.path.join(RES, f'sweep_a75c{cap}_death.json')
    if not os.path.exists(path):
        return None
    sw = json.load(open(path))
    rows = {r['sex']: r for r in sw['rows'] if abs(float(r['lam']) - HEAD_LAM) < 1e-12}
    if 1 not in rows or 2 not in rows:
        return None
    c = 0.5 * (rows[1]['colos'] + rows[2]['colos'])
    return dict(cap=sw.get('cap'), rounds=sw.get('rounds'), rollouts=sw.get('rollouts'),
                colos=c, death_per_100k=0.5 * (rows[1]['death'] + rows[2]['death']) * 1e5,
                colos_men=rows[1]['colos'], colos_women=rows[2]['colos'],
                engine_colos_forecast=ENGINE_PER_MODEL_COLOS * c)


def solve_rounds(cap, rounds, rollouts):
    if rounds is None:
        rounds = 4 if cap >= 1500 else 6
    if rollouts is None:
        rollouts = 300 if cap >= 1500 else 150
    return rounds, rollouts


def analyse_age75(n_total, cap):
    missing = []
    T75 = a75_tag(cap)
    tags = ['q10y', BF10, ADAPT, T75, 'q5y', 'dp_death_lam0.00069_q5y']
    A = load_arms(tags, n_total, missing)
    res = dict(cap=cap, arm_tag=T75, policy=a75_arm(cap), in_model=a75_in_model(cap), rows={}, contrasts={},
               missing=missing)
    for t in tags[:4]:
        if t in A:
            res['rows'][t] = agg(A[t])
    pairs = [('q10y', BF10), (BF10, 'q10y'), (ADAPT, 'q10y'), (ADAPT, BF10), (T75, 'q10y'), (T75, BF10),
             (T75, ADAPT), ('dp_death_lam0.00069_q5y', 'q5y')]
    for a, b in pairs:
        if a in A and b in A:
            res['contrasts'][f'{a} - {b}'] = paired_all(A[a], A[b])
    c = res['contrasts']
    k1 = f'{T75} - {ADAPT}'
    if k1 in c and ADAPT in A and 'q10y' in A:
        # share of the unrestricted policy's advantage over 10-yearly lost when
        # decisions end at 75 ("about half ... comes from examinations at 76-80")
        res['share_of_advantage_from_76_80'] = c[k1]['death']['mean'] / -c[f'{ADAPT} - q10y']['death']['mean']
    path = os.path.join(OUT_DIR, OUT['age75'].format(n=n_total))
    prior = json.load(open(path)) if os.path.exists(path) else {}
    out = dict(n=n_total, lam=HEAD_LAM, seeds='evaluation (engine_runner.BASE_SEED + 1000 i)',
               by_cap={**prior.get('by_cap', {}), str(cap): res})
    save(OUT['age75'].format(n=n_total), out)
    return out


# ----------------------------------------------------------------------------- (4) solver robustness, seed 1
ROB_TAG = 'rob_seed1_lam0.001561'


def rob_arm():
    from .robustness import tag_of, LAM
    from .sweep import policy_path
    return {'kind': 'policy', 'policy_male': policy_path('death', LAM, 1, tag_of('seed1')),
            'policy_female': policy_path('death', LAM, 2, tag_of('seed1')), 'observed_class': False}


def solve_rob_seed1(workers):
    from .robustness import tag_of, LAM, VARIANTS
    from .sweep import run_sweep
    cfg = VARIANTS['seed1']
    run_sweep(KERNELS, 'death', lams=[LAM], tag=tag_of('seed1'), workers=workers, cap=1500, rounds=4, rollouts=300,
              p_ref=cfg['p_ref'], seed=cfg['seed'])


def analyse_robustness(n_total):
    missing = []
    A = load_arms([ROB_TAG, ADAPT, 'q10y'], n_total, missing)
    out = dict(n=n_total, arm=ROB_TAG, policy=rob_arm(), seeds='evaluation (engine_runner.BASE_SEED + 1000 i)',
               missing=missing, rows={}, contrasts={})
    for t, a in A.items():
        out['rows'][t] = agg(a)
    if ROB_TAG in A:
        cs = [A[ROB_TAG][s]['counters'] for s in sorted(A[ROB_TAG])]
        out['hook_counters'] = {k: int(sum(c.get(k, 0) for c in cs)) for k in sorted(set().union(*cs))}
        for ref in (ADAPT, 'q10y'):
            if ref in A:
                out['contrasts'][f'{ROB_TAG} - {ref}'] = paired_all(A[ROB_TAG], A[ref])
        if ADAPT in A:
            out['identical_outcomes_to_headline'] = bool(all(
                np.array_equal(A[ROB_TAG][s]['death'], A[ADAPT][s]['death'])
                and np.array_equal(A[ROB_TAG][s]['colos'], A[ADAPT][s]['colos']) for s in A[ROB_TAG]))
    save(OUT['robustness'].format(n=n_total), out)
    return out


# ----------------------------------------------------------------------------- (5) ad hoc contrasts
SCORE_KEYS = ['uninformative', '0.55', '0.60', '0.65', '0.70', 'ceiling']
ADH_ALPHAS = [0.7, 0.5, 0.3]
T2_ARMS = ['none', 'q10y', BF10, ADAPT, 'q10y_surv', 'dp_death_lam0.001189_surv', 'us_q10y_surv', 'q5y', BF5,
           'dp_death_lam0.00069_q5y']
S17_ARMS = ['us_q10y', 'dp_death_lam0.00107_us', 'dp_death_lam0.00101_us', 'rule_52_10_5_3_3',
            'dp_death_lam0.001561_obsclass', 'us_q10y_surv_long']


def bootstrap_eff_gain(N, Q, A, B=20_000, seed=None):
    """Deaths averted per colonoscopy vs no screening, arm A relative to arm Q
    (ratio - 1, %), with a paired chunk bootstrap: chunk indices are resampled with
    replacement jointly for the three arms and the pooled ratio is recomputed.
    Same statistic, resampling scheme and rng seed as dp.paired_tables.bootstrap_gain
    (which also writes this note's number to paired_tables.json), so the two files
    give the identical interval."""
    if seed is None:
        from .paired_tables import BOOT_RNG_SEED
        seed = BOOT_RNG_SEED
    seeds = sorted(set(N) & set(Q) & set(A))
    dn = np.array([N[s]['death'].sum() for s in seeds], float)
    dq = np.array([Q[s]['death'].sum() for s in seeds], float)
    da = np.array([A[s]['death'].sum() for s in seeds], float)
    cq = np.array([Q[s]['colos'].sum() for s in seeds], float)
    ca = np.array([A[s]['colos'].sum() for s in seeds], float)

    def ratio(ix):
        ea = (dn[ix].sum(-1) - da[ix].sum(-1)) / ca[ix].sum(-1)
        eq = (dn[ix].sum(-1) - dq[ix].sum(-1)) / cq[ix].sum(-1)
        return 100 * (ea / eq - 1)
    k = len(seeds)
    point = float(ratio(np.arange(k)))
    rng = np.random.default_rng(seed)
    bs = ratio(rng.integers(0, k, size=(B, k)))
    return dict(gain_pct=point, ci95_percentile=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                bootstrap_se=float(bs.std(ddof=1)), n_chunks=k, n_resamples=B, rng_seed=seed,
                method='paired chunk bootstrap (same resampled chunk indices for none, reference and arm), percentile CI')


def analyse_contrasts(n_total=1_000_000, n_adh=200_000, pipeline_sd=12.0):
    out = dict(n=n_total, seeds='evaluation (engine_runner.BASE_SEED + 1000 i)', reference=ADAPT)
    # (a) score ladder and score-stratified fixed programme minus the adaptive policy without a score
    miss = []
    stags = [f'score_{k}_n{n_total}' for k in SCORE_KEYS] + [f'scorefixed_0.60_n{n_total}',
                                                               'dp_death_lam0.001561_obsclass']
    A = load_arms(['none', ADAPT] + stags, n_total, miss)
    sec = dict(arms={}, contrasts={}, missing=miss)
    for t in [x for x in ['none', ADAPT] + stags if x in A]:
        sec['arms'][t] = agg(A[t])
        if t != 'none' and 'none' in A:
            sec['arms'][t].update(efficiency(sec['arms'][t], sec['arms']['none']))
    if ADAPT in A:
        for t in stags:
            if t in A:
                sec['contrasts'][f'{t} - {ADAPT}'] = paired_all(A[t], A[ADAPT])
    out['score'] = sec
    _CACHE.clear()
    # (b) adherence, n = 200,000
    miss = []
    atags = ['none', 'q10y', ADAPT]
    for al in ADH_ALPHAS:
        t = f'{al:g}'.replace('.', '')
        atags += [f'q10y_a{t}', f'q10y_recall_a{t}', f'dp_a{t}']
    A = load_arms(atags, n_adh, miss)
    sec = dict(n=n_adh, arms={}, contrasts={}, missing=miss)
    for t in [x for x in atags if x in A]:
        r = agg(A[t])
        if t != 'none' and 'none' in A:
            base = agg(A['none'])
            r['death_reduction_pct_vs_none'] = 100 * (base['death'] - r['death']) / base['death']
        sec['arms'][t] = r
    if ADAPT in A and 'q10y' in A:
        sec['contrasts'][f'{ADAPT} - q10y (alpha 1.0)'] = paired_all(A[ADAPT], A['q10y'])
    for al in ADH_ALPHAS:
        t = f'{al:g}'.replace('.', '')
        for ref in (f'q10y_recall_a{t}', f'q10y_a{t}'):
            if f'dp_a{t}' in A and ref in A:
                c = paired_all(A[f'dp_a{t}'], A[ref])
                c['colos_fewer_pct'] = 100 * (1 - sec['arms'][f'dp_a{t}']['colos'] / sec['arms'][ref]['colos'])
                sec['contrasts'][f'dp_a{t} - {ref}'] = c
    out['adherence'] = sec
    _CACHE.clear()
    # (c) bootstrap note under Table S11 and (d) Table 2 / S17 rows incl. complication deaths
    miss = []
    A = load_arms(T2_ARMS + S17_ARMS, n_total, miss)
    out['bootstrap_s11'] = (bootstrap_eff_gain(A['none'], A['q10y'], A[ADAPT])
                            if all(t in A for t in ('none', 'q10y', ADAPT)) else None)
    sec = dict(arms={}, comp_contrasts={}, missing=miss)
    for t in [x for x in T2_ARMS + S17_ARMS if x in A]:
        r = agg(A[t])
        if t != 'none' and 'none' in A:
            r.update(efficiency(r, sec['arms']['none']))
        sec['arms'][t] = r
        for ref in ('q10y', ADAPT):
            if t != ref and ref in A:
                sec['comp_contrasts'][f'{t} - {ref}'] = paired(A[t], A[ref], 'comp')
    out['table2_s17'] = sec
    # (e) headline contrasts with a pipeline SD added in quadrature
    q = {}
    for ref in ('q10y', BF10):
        if ADAPT in A and ref in A:
            p = paired(A[ADAPT], A[ref], 'death')
            q[f'{ADAPT} - {ref}'] = dict(mean=p['mean'], se=p['se'], se_with_pipeline=float(np.hypot(p['se'], pipeline_sd)),
                                         ratio_to_se_with_pipeline=float(abs(p['mean']) / np.hypot(p['se'], pipeline_sd)))
    out['pipeline_quadrature'] = dict(pipeline_sd=pipeline_sd, contrasts=q)
    _CACHE.clear()
    save(OUT['contrasts'], out)
    return out


# ----------------------------------------------------------------------------- old-seed checks
def _require_policies(arm):
    for s in ('policy_male', 'policy_female'):
        if not os.path.exists(arm[s]):
            raise FileNotFoundError(f'{arm[s]} (solve the policy first)')


def check_old_seeds(which, n_total, cap=None, run=False, workers=6):
    arm, tag = (a75_arm(cap), a75_tag(cap)) if which == 'age75' else (rob_arm(), ROB_TAG)
    n_chunks = int(np.ceil(n_total / CHUNK))
    jobs = job_list(arm, 'oldseed_check/' + tag, n_total, CHUNK, seeds=estimation_chunk_seeds(n_chunks))
    if run:
        _require_policies(arm)
        run_jobs(jobs, workers=workers)
    A = load_arm(tag, n_total, old=True)
    rep = REPORTED_OLD_SEEDS[which]
    if A is None:
        print(f'  old-seed {tag}: not run'); return None
    r = agg(A)
    good = abs(r['colos'] - rep['colos']) < 0.0006 and abs(r['death'] - rep['deaths']) < 0.051
    print(f"  old-seed {tag} (n={n_total:,}): colos {r['colos']:.3f} (reported {rep['colos']}), deaths "
          f"{r['death']:.1f} +- {r['death_se']:.1f} (reported {rep['deaths']})"
          + ('' if n_total == 1_000_000 else '  [reported values are for n = 1,000,000]')
          + ('  REPRODUCED' if good else '  NOT reproduced'), flush=True)
    return good


# ----------------------------------------------------------------------------- markdown
def write_md(n_total=1_000_000):
    def load(name):
        p = os.path.join(OUT_DIR, name.format(n=n_total))
        return json.load(open(p)) if os.path.exists(p) else None
    lab = lambda t: LABEL.get(t, t)
    L = ['# Extra manuscript tables (engine, evaluation seeds disjoint from the estimation cohorts)', '',
         'Generated by `python -m dp.extra_tables`. Mean +- SE over chunk pairs (ddof 1) unless stated.', '']
    d = load(OUT['by_sex'])
    if d:
        L += [f"## S18. Outcomes by sex (n = {d['n']:,}; within-sex, chunk-paired; adaptive lambda = 0.001561 - arm)", '',
              '| arm | men: colos | men: deaths /100k | men: adaptive - arm | women: colos | women: deaths /100k | women: adaptive - arm |',
              '|---|---|---|---|---|---|---|']
        for t, a in d['arms'].items():
            c = d['contrasts'].get(f'{ADAPT} - {t}')
            cm = pm(c['1']['death']) if c else '(reference)'
            cf = pm(c['2']['death']) if c else '(reference)'
            L.append(f"| {lab(t)} | {a['1']['colos']:.3f} | {a['1']['death']:.1f} | {cm} | {a['2']['colos']:.3f} | "
                     f"{a['2']['death']:.1f} | {cf} |")
        if d['missing']:
            L.append(f"\nMissing arms: {', '.join(d['missing'])}")
        L.append('')
    d = load(OUT['lifeyear'])
    if d:
        L += ['## S23. Life-year objective: in-model forecast vs engine, relative to 10-yearly screening', '',
              '| policy (lambda) | in-model colos | in-model dLY /1000 | engine dcolos | engine dLY /1000 | in-model ddeaths /100k | engine ddeaths /100k |',
              '|---|---|---|---|---|---|---|']
        for r in d['rows'] + [dict(d['headline'], lam='headline 0.001561')]:
            im = r.get('in_model'); en = r.get('engine')
            if not im:
                continue
            L.append(f"| {r['lam']} | {im['colos']:.2f} | {im['d_ly_per_1000_vs_q10y']:+.1f} | "
                     + (f"{en['vs_q10y']['colos']['mean']:+.2f} | {pm(en['vs_q10y']['ly'])} | " if en else 'n/a | n/a | ')
                     + f"{im['d_death_per_100k_vs_q10y']:+.0f} | " + (f"{pm(en['vs_q10y']['death'], 0)} |" if en else 'n/a |'))
        f = d['footnote']
        L.append('')
        L.append(f"Footnote: in-model 10-yearly vs none {f['in_model']['deaths_averted_per_100k']:.0f} deaths averted /100k, "
                 f"{f['in_model']['ly_gained_per_1000']:.1f} LY gained /1000.")
        if 'engine_all_persons' in f:
            e = f['engine_all_persons']
            L.append(f"Engine (n = {e['n']:,}, all persons): {pm(e['deaths_averted_per_100k'])} deaths averted /100k, "
                     f"{pm(e['ly_gained_per_1000'])} LY gained /1000.")
        if f.get('engine_alive_undiagnosed_at_40'):
            e = f['engine_alive_undiagnosed_at_40']
            L.append(f"Engine, alive and undiagnosed at 40 (n = {e['n_masked']:,}): {pm(e['deaths_averted_per_100k'])} deaths averted /100k.")
        if d.get('at_q10y_volume'):
            v = d['at_q10y_volume']
            L.append(f"At the 10-yearly volume (lambda {v['lam']}): in-model {v['in_model_d_ly_per_1000']:+.1f}, engine "
                     f"{pm(v['engine_d_ly_per_1000'])} LY /1000 (engine dcolos {v['engine_d_colos']:+.2f}).")
        if d['missing']:
            L.append(f"Missing: {', '.join(d['missing'])}")
        L.append('')
    d = load(OUT['age75'])
    if d:
        for cap, r in d['by_cap'].items():
            T75 = r['arm_tag']; c = r['contrasts']
            L += [f"## Table 5B. Decisions ending at 75 (lambda = 0.001561, cap {cap}; n = {d['n']:,})", '',
                  '| arm | colos | deaths /100k | d deaths vs 10-yearly | d deaths vs best fixed | d LY vs 10-yearly |',
                  '|---|---|---|---|---|---|']
            for t in ('q10y', BF10, ADAPT, T75):
                if t not in r['rows']:
                    continue
                def g(ref, key):
                    k = f'{t} - {ref}'
                    return '(reference)' if t == ref else (pm(c[k][key]) if k in c else 'n/a')
                L.append(f"| {lab(t)} | {r['rows'][t]['colos']:.3f} | {r['rows'][t]['death']:.1f} | "
                         f"{g('q10y', 'death')} | {g(BF10, 'death')} | {g('q10y', 'ly')} |")
            k = f'{T75} - {ADAPT}'
            if k in c:
                L.append(f"\nAge-75 policy - unrestricted policy: deaths {pm(c[k]['death'])}, LY {pm(c[k]['ly'])} per 1000; "
                         f"share of the unrestricted advantage over 10-yearly from 76-80: {r.get('share_of_advantage_from_76_80', float('nan')):.2f}.")
            k = 'dp_death_lam0.00069_q5y - q5y'
            if k in c:
                L.append(f"lambda = 0.00069 - 5-yearly: LY {pm(c[k]['ly'])} per 1000.")
            if r.get('in_model'):
                im = r['in_model']
                L.append(f"In-model: colos {im['colos']:.3f} (engine forecast {im['engine_colos_forecast']:.3f}), deaths {im['death_per_100k']:.1f}.")
            if r['missing']:
                L.append(f"Missing: {', '.join(r['missing'])}")
            L.append('')
    d = load(OUT['robustness'])
    if d and d['rows'].get(ROB_TAG):
        r = d['rows'][ROB_TAG]; c = d['contrasts']
        L += [f"## S13 footnote. Rollout-seed-1 re-solve (n = {d['n']:,})", '',
              f"colos {r['colos']:.3f}, CRC deaths {r['death']:.1f} +- {r['death_se']:.1f}; vs headline "
              f"{pm(c.get(f'{ROB_TAG} - {ADAPT}', {}).get('death'))}; vs 10-yearly {pm(c.get(f'{ROB_TAG} - q10y', {}).get('death'))}; "
              f"hook counters {d.get('hook_counters')}", '']
    d = load(OUT['contrasts'])
    if d:
        s = d['score']
        L += ['## Score arms minus the adaptive policy without a score (S15; Section 6.7)', '',
              '| arm | colos | deaths /100k | d colos | d deaths | d dx |', '|---|---|---|---|---|---|']
        for k, v in s['contrasts'].items():
            t = k.split(' - ')[0]
            L.append(f"| {t} | {s['arms'][t]['colos']:.3f} | {s['arms'][t]['death']:.1f} | {v['colos']['mean']:+.3f} | "
                     f"{pm(v['death'])} | {pm(v['dx'])} |")
        a = d['adherence']
        L += ['', f"## Adherence (S8; n = {a['n']:,}; person-level paired SE in brackets)", '',
              '| contrast | d colos | colos fewer % | d deaths: chunk SE [person SE] |', '|---|---|---|---|']
        for k, v in a['contrasts'].items():
            L.append(f"| {k} | {v['colos']['mean']:+.3f} | {v.get('colos_fewer_pct', float('nan')):.1f} | "
                     f"{pm(v['death'])} [{v['death']['se_person']:.1f}] |")
        b = d.get('bootstrap_s11')
        if b:
            L += ['', f"S11 bootstrap: deaths averted per colonoscopy, adaptive vs 10-yearly: {b['gain_pct']:+.1f} % "
                      f"(95 % CI {b['ci95_percentile'][0]:.1f} to {b['ci95_percentile'][1]:.1f} %, {b['n_resamples']:,} resamples)."]
        t2 = d['table2_s17']
        L += ['', '## Table 2 / S17 arms with complication deaths', '',
              '| arm | colos | deaths /100k (SE) | dx /100k (SE) | deaths averted /1000 colos | dx averted /1000 colos | comp deaths /100k |',
              '|---|---|---|---|---|---|---|']
        for t, r in t2['arms'].items():
            L.append(f"| {lab(t)} | {r['colos']:.3f} | {r['death']:.1f} ({r['death_se']:.1f}) | {r['dx']:.1f} ({r['dx_se']:.1f}) | "
                     f"{r.get('deaths_averted_per_1000_colos', float('nan')):.2f} | {r.get('dx_averted_per_1000_colos', float('nan')):.2f} | "
                     f"{r['comp']:.1f} |")
        q = d['pipeline_quadrature']
        L += ['', f"Pipeline SD {q['pipeline_sd']:g} in quadrature: " + '; '.join(
            f"{k}: {v['mean']:+.1f} +- {v['se_with_pipeline']:.1f}" for k, v in q['contrasts'].items()), '']
    md = os.path.join(OUT_DIR, 'extra_tables.md')
    with open(md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('saved', md, flush=True)


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--by-sex', action='store_true')
    ap.add_argument('--lifeyear', action='store_true')
    ap.add_argument('--age75', action='store_true')
    ap.add_argument('--robustness', action='store_true')
    ap.add_argument('--contrasts', action='store_true')
    ap.add_argument('--all', action='store_true', help='analyse all five sections')
    ap.add_argument('--solve', action='store_true', help='--age75 / --robustness: solve the policy')
    ap.add_argument('--run', action='store_true', help='--age75 / --robustness: run the engine arm')
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--check-old-seeds', action='store_true',
                    help='--age75 / --robustness: run/compare on the estimation seeds (verification only)')
    ap.add_argument('--cap', type=int, default=1500, help='--age75: belief-point cap of the age-75 policy')
    ap.add_argument('--rounds', type=int, default=None, help='--age75 --solve (default 4 at cap 1500, else 6)')
    ap.add_argument('--rollouts', type=int, default=None, help='--age75 --solve (default 300 at cap 1500, else 150)')
    ap.add_argument('--n', type=int, default=1_000_000)
    ap.add_argument('--n-grid', type=int, default=200_000, help='--lifeyear: engine size of the life-year grid arms')
    ap.add_argument('--n-adh', type=int, default=200_000, help='--contrasts: engine size of the adherence arms')
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    if a.all:
        a.by_sex = a.lifeyear = a.age75 = a.robustness = a.contrasts = True
    act = a.solve or a.run or a.check_old_seeds
    analyse = a.analyse or not act
    if a.age75:
        if a.solve:
            from .age75_arms import solve
            rounds, rollouts = solve_rounds(a.cap, a.rounds, a.rollouts)
            solve('a75', [HEAD_LAM], a.cap, rounds, rollouts, min(a.workers, 2))
        if a.check_old_seeds:
            check_old_seeds('age75', a.n, a.cap, run=a.run, workers=a.workers)
        elif a.run:
            _require_policies(a75_arm(a.cap))
            run_jobs(job_list(a75_arm(a.cap), a75_tag(a.cap), a.n, CHUNK), workers=a.workers)
        if analyse and not a.check_old_seeds:
            analyse_age75(a.n, a.cap)
    if a.robustness:
        if a.solve:
            solve_rob_seed1(min(a.workers, 2))
        if a.check_old_seeds:
            check_old_seeds('robustness', a.n, run=a.run, workers=a.workers)
        elif a.run:
            _require_policies(rob_arm())
            run_jobs(job_list(rob_arm(), ROB_TAG, a.n, CHUNK), workers=a.workers)
        if analyse and not a.check_old_seeds:
            analyse_robustness(a.n)
    _CACHE.clear()
    if a.by_sex and analyse:
        analyse_by_sex(a.n)
        _CACHE.clear()
    if a.lifeyear and analyse:
        analyse_lifeyear(a.n_grid, a.n)
        _CACHE.clear()
    if a.contrasts and analyse:
        analyse_contrasts(a.n, a.n_adh)
    if analyse:
        write_md(a.n)


if __name__ == '__main__':
    main()
