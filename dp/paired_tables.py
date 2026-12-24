"""Generating script for the manuscript's engine tables, recomputed from the
cached per-chunk engine output under results/dp/runs/ on the default
EVALUATION seeds (dp.engine_runner.chunk_seeds; chunk paths from
dp.engine_runner.job_list, never from a directory glob).

Where the blocks of results/dp/paired_tables.{json,md} appear in the paper:
  table2 / table2_rows   Table 2 (per-arm values and SEs, per-1000 measures, complication deaths)
  s17 / s17_rows         Supplementary Table S17 (arms not shown in Table 2; same columns)
  table4                 every arm's aggregate (Table 2 / S17 rows are looked up here)
  table3                 Table 3, first nine rows (paired; colos / deaths / dx, + comp, LY)
  table5                 Supplementary Table S11 (chunk SE, t(19) CI, person SE, Holm p, comp, LY)
  table6                 Supplementary Table S5 (by true risk class)
  table1_engine / _model Table 1A (engine on persons alive and undiagnosed at the age-40 decision)
  bootstrap              relative gain in deaths / diagnoses averted per colonoscopy, 95% CI
                         (paired chunk bootstrap, as in the note under S11)
  prose                  derived percentages and ranges quoted in Section 6.2

Statistics. Arms share chunk seeds, so every contrast is population-paired.
Two standard errors are reported for each paired difference: the chunk-level
SE (20 chunk pairs, ddof = 1, the manuscript's convention, with a t(19) 95 %
interval) and the person-level SE (the chunks contain the same persons in the
same order, so per-person outcome differences are available; SE = sd / sqrt(N)).
Holm-adjusted two-sided p-values (t with 19 df) are given for the family of
death contrasts of Supplementary Table S11 (the seven PAIRS).

The age-40 snapshot mask (Table 1A) is read from the quarterly-recorded
no-screening arm 'none_qr' (same evaluation seeds and persons as 'none';
identity asserted person by person: risk, sex and death_year).

python -m dp.paired_tables [--n 1000000] [--allow-missing] [--bootstrap 20000]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy import stats

from .common import RES, MAP18_TO_CLIN
from .engine_runner import aggregate, efficiency, job_list, class_thresholds, chunk_seeds

HEAD = ['none', 'q10y', 'bestfixed_q10y_54_64_74', 'dp_death_lam0.001561_q10y', 'dp_inc_lam0.005125_q10y',
        'rule_52_10_5_3_3', 'q5y', 'bestfixed_q5y_48_54_60_66_72_78', 'dp_death_lam0.00069_q5y',
        'dp_inc_lam0.001724_q5y', 'dp_death_lam0.001561_obsclass']
# surveillance / US-programme arms (dp.surveillance_arms) needed by Table 2, Table 3 and S17
EXTRA = ['q10y_surv', 'dp_death_lam0.001189_surv', 'us_q10y', 'us_q10y_surv', 'us_q10y_surv_long',
         'dp_death_lam0.00107_us', 'dp_death_lam0.00101_us']
MASK_ARM = 'none_qr'
PAIRS = [('dp_death_lam0.001561_q10y', 'q10y'), ('dp_death_lam0.001561_q10y', 'bestfixed_q10y_54_64_74'),
         ('dp_death_lam0.00069_q5y', 'q5y'), ('dp_death_lam0.00069_q5y', 'bestfixed_q5y_48_54_60_66_72_78'),
         ('dp_death_lam0.001561_obsclass', 'q10y'), ('rule_52_10_5_3_3', 'q10y'), ('bestfixed_q10y_54_64_74', 'q10y')]
# S11 rows whose first arm is an adaptive policy and whose comparator is a screening-only programme
ADAPTIVE_PAIRS = PAIRS[:5]
TABLE2_ROWS = [('No screening', 'none'), ('Fixed 10-yearly (50/60/70)', 'q10y'),
               ('Best fixed at that volume (54/64/74)', 'bestfixed_q10y_54_64_74'),
               ('Adaptive, lambda = 0.001561', 'dp_death_lam0.001561_q10y'),
               ('10-yearly + CMOST surveillance', 'q10y_surv'),
               ('Adaptive, lambda = 0.001189', 'dp_death_lam0.001189_surv'),
               ('US programme + USMSTF-2020 surveillance', 'us_q10y_surv'),
               ('Fixed 5-yearly (50-75)', 'q5y'),
               ('Best fixed at that volume (48-78, 6-yearly)', 'bestfixed_q5y_48_54_60_66_72_78'),
               ('Adaptive, lambda = 0.00069', 'dp_death_lam0.00069_q5y')]
TABLE2_NOTE_ROWS = [('US programme + USMSTF-2020 surveillance, long end (table note)', 'us_q10y_surv_long')]
S17_ROWS = [('US programme, screening only (45-75)', 'us_q10y'), ('Adaptive, lambda = 0.00107', 'dp_death_lam0.00107_us'),
            ('Adaptive, lambda = 0.00101', 'dp_death_lam0.00101_us'),
            ('Three-tier rule (52; 10/5/3/3)', 'rule_52_10_5_3_3'),
            ('Adaptive + observed risk class, lambda = 0.001561', 'dp_death_lam0.001561_obsclass')]
TABLE3_PAIRS = [('dp_death_lam0.001561_q10y', 'q10y'), ('dp_death_lam0.001561_q10y', 'bestfixed_q10y_54_64_74'),
                ('dp_death_lam0.00069_q5y', 'q5y'), ('dp_death_lam0.00069_q5y', 'bestfixed_q5y_48_54_60_66_72_78'),
                ('dp_death_lam0.001189_surv', 'q10y_surv'), ('dp_death_lam0.001189_surv', 'us_q10y_surv'),
                ('dp_death_lam0.00107_us', 'us_q10y_surv'), ('dp_death_lam0.00101_us', 'us_q10y_surv'),
                ('dp_death_lam0.001561_obsclass', 'q10y')]
BOOT_PAIRS = [('dp_death_lam0.001561_q10y', 'q10y'), ('dp_death_lam0.00069_q5y', 'q5y'),
              ('dp_death_lam0.001561_q10y', 'bestfixed_q10y_54_64_74'),
              ('dp_death_lam0.00069_q5y', 'bestfixed_q5y_48_54_60_66_72_78')]
BOOT_RNG_SEED = 12345
CUTS = (0.5, 0.8, 0.95, 0.965, 0.98)
KEEP = ('crc_death', 'comp_death', 'diagnosed', 'n_policy_colo', 'death_year', 'dx_year', 'risk', 'sex')


def arm_paths(tag, n_total=1_000_000):
    """Chunk files of an arm on the default evaluation seeds (job_list order)."""
    return [j['out_path'] for j in job_list({}, tag, n_total, 50_000)]


def missing_chunks(tag, n_total=1_000_000):
    return sum(not os.path.exists(p) for p in arm_paths(tag, n_total))


def _load_small(p):
    """The per-person arrays the tables need (no hook logs or recorders)."""
    z = np.load(p, allow_pickle=True)
    d = {k: z[k] for k in KEEP if k in z.files}
    d['summary'] = json.loads(str(z['summary']))
    return d


def load_arm(tag, n_chunks=None, n_total=None):
    """{seed: chunk dict} on the default evaluation seeds; every chunk must exist."""
    n_total = n_total or 50_000 * (n_chunks or 20)
    out = {}
    for p in arm_paths(tag, n_total):
        if not os.path.exists(p):
            raise FileNotFoundError(f"arm '{tag}': missing chunk {p}")
        d = _load_small(p)
        out[d['summary']['seed']] = d
    return out


def per_chunk(d):
    dy = d['death_year'].astype(int)
    n = len(dy)
    return dict(n=n, death=(d['crc_death'] & (dy >= 40)).sum() / n * 1e5,
                comp=(d['comp_death'] & (dy >= 40)).sum() / n * 1e5, dx=d['diagnosed'].sum() / n * 1e5,
                colos=d['n_policy_colo'].sum() / n, ly=np.maximum(dy - 1 - 40, 0).sum() / n * 1e3)


def person_vec(d, key):
    dy = d['death_year'].astype(int)
    return {'death': (d['crc_death'] & (dy >= 40)).astype(float) * 1e5,
            'comp': (d['comp_death'] & (dy >= 40)).astype(float) * 1e5,
            'dx': d['diagnosed'].astype(float) * 1e5,
            'colos': d['n_policy_colo'].astype(float),
            'ly': np.maximum(dy - 1 - 40, 0).astype(float) * 1e3}[key]


def paired(A, B, key):
    seeds = sorted(set(A) & set(B))
    dc = np.array([per_chunk(A[s])[key] - per_chunk(B[s])[key] for s in seeds])
    k = len(dc)
    se = dc.std(ddof=1) / np.sqrt(k)
    tcrit = stats.t.ppf(0.975, k - 1)
    pv = np.concatenate([person_vec(A[s], key) - person_vec(B[s], key) for s in seeds])
    se_p = pv.std(ddof=1) / np.sqrt(len(pv))
    t = dc.mean() / se if se > 0 else float('inf')
    return dict(mean=float(dc.mean()), se_chunk=float(se), n_chunks=k, ci95_t=[float(dc.mean() - tcrit * se), float(dc.mean() + tcrit * se)],
                t=float(t), p_two_sided=float(2 * stats.t.sf(abs(t), k - 1)), se_person=float(se_p), n_persons=int(len(pv)),
                ratio_to_se=float(abs(dc.mean()) / se) if se > 0 else float('inf'))


def holm(pvals):
    order = np.argsort(pvals); m = len(pvals); adj = np.zeros(m); run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * pvals[idx]); adj[idx] = min(1.0, run)
    return adj.tolist()


def chunk_se(arm, key):
    v = np.array([per_chunk(arm[s])[key] for s in sorted(arm)])
    return float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float('nan')


def bootstrap_gain(arms, a, b, n_boot=20_000, seed=BOOT_RNG_SEED):
    """Relative gain (%) of events averted per colonoscopy versus no screening,
    arm a over arm b, with a paired chunk bootstrap: the same resampled chunk
    indices for 'none', a and b; the statistic is computed from pooled sums,
    as in Table 2: (sum none events - sum arm events) / sum arm colonoscopies."""
    seeds = sorted(set(arms['none']) & set(arms[a]) & set(arms[b]))

    def cols(t):
        r = [per_chunk(arms[t][s]) for s in seeds]
        n = np.array([x['n'] for x in r], float)
        return (np.array([x['death'] for x in r]) * n / 1e5, np.array([x['dx'] for x in r]) * n / 1e5,
                np.array([x['colos'] for x in r]) * n)
    d0, x0, _ = cols('none'); da, xa, ca = cols(a); db, xb, cb = cols(b)

    def stat(ix, ev0, eva, evb):
        ea = (ev0[ix].sum() - eva[ix].sum()) / ca[ix].sum()
        eb = (ev0[ix].sum() - evb[ix].sum()) / cb[ix].sum()
        return 100 * (ea / eb - 1)
    rng = np.random.default_rng(seed)
    k = len(seeds)
    idx = rng.integers(0, k, size=(n_boot, k))
    full = np.arange(k)
    out = dict(n_chunks=k, n_resamples=n_boot, rng_seed=seed,
               method='paired chunk bootstrap (same chunk indices for none, a, b), percentile 95% CI, pooled sums')
    for nm, ev0, eva, evb in (('deaths', d0, da, db), ('diagnoses', x0, xa, xb)):
        bs = np.array([stat(ix, ev0, eva, evb) for ix in idx])
        out[nm] = dict(gain_pct=float(stat(full, ev0, eva, evb)),
                       ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                       boot_se=float(bs.std(ddof=1)))
    return out


def snapshot_masks(arms_none, n_total):
    """{seed: mask alive & undiagnosed at the age-40 decision} from the quarterly
    arm 'none_qr', chunk by chunk, asserting person identity with 'none'."""
    out = {}
    for p in arm_paths(MASK_ARM, n_total):
        if not os.path.exists(p):
            raise FileNotFoundError(f"quarterly arm '{MASK_ARM}': missing chunk {p} (needed for the Table 1A mask)")
        z = np.load(p, allow_pickle=True)
        seed = json.loads(str(z['summary']))['seed']
        ref = arms_none[seed]
        assert np.array_equal(z['risk'], ref['risk']) and np.array_equal(z['sex'], ref['sex']) \
            and np.array_equal(z['death_year'], ref['death_year']), \
            f'{MASK_ARM} seed {seed}: persons or outcomes differ from the none arm'
        out[seed] = MAP18_TO_CLIN[z['qr'][157]] >= 0
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1_000_000, help='persons per arm (50,000-person chunks)')
    ap.add_argument('--allow-missing', action='store_true',
                    help='drop missing surveillance/US arms (EXTRA) and every row and contrast that needs them '
                         '(default: fail, listing the missing arms)')
    ap.add_argument('--bootstrap', type=int, default=20_000, help='bootstrap resamples (0 = skip)')
    ap.add_argument('--out', default=os.path.join(RES, 'paired_tables.json'))
    a = ap.parse_args(argv)
    n_total = a.n
    want = HEAD + EXTRA
    miss = {t: missing_chunks(t, n_total) for t in want + [MASK_ARM]}
    miss = {t: k for t, k in miss.items() if k}
    hard = [t for t in miss if t not in EXTRA or not a.allow_missing]
    if hard:
        raise SystemExit('paired_tables: missing chunk files on the evaluation seeds for: '
                         + ', '.join(f'{t} ({miss[t]}/{n_total // 50_000})' for t in hard)
                         + ('' if a.allow_missing else ' (surveillance/US arms can be dropped with --allow-missing)'))
    tags = [t for t in want if t not in miss]
    arms = {t: load_arm(t, n_total=n_total) for t in tags}
    n_chunks = len(arms['none'])
    seeds = sorted(arms['none'])
    assert seeds == sorted(chunk_seeds(n_chunks)), 'chunk seeds are not the default evaluation seeds'
    for t in tags[1:]:
        assert sorted(arms[t]) == seeds, t
        for s in seeds:
            assert np.array_equal(arms['none'][s]['risk'], arms[t][s]['risk']), (t, s)
    out = dict(n_chunks=n_chunks, n_per_arm=n_total, seeds='evaluation (engine_runner.BASE_SEED + 1000 i)',
               chunk_seeds=seeds, missing_arms_dropped=sorted(miss))
    have = lambda *ts: all(t in arms for t in ts)
    # ---- Table 2 / S17: per-arm aggregates (key 'table4': Table 4 of the earlier numbering)
    paths = {t: arm_paths(t, n_total) for t in tags}
    base = aggregate(paths['none'])
    t4 = {}
    for t in tags:
        r = aggregate(paths[t])
        if t != 'none':
            r.update(efficiency(r, base))
        r['comp_death_se'] = chunk_se(arms[t], 'comp')
        t4[t] = r
    out['table4'] = t4
    out['table2_rows'] = [dict(label=l, arm=t) for l, t in TABLE2_ROWS + TABLE2_NOTE_ROWS if t in t4]
    out['table2'] = {t: t4[t] for _, t in TABLE2_ROWS + TABLE2_NOTE_ROWS if t in t4}
    out['s17_rows'] = [dict(label=l, arm=t) for l, t in S17_ROWS if t in t4]
    out['s17'] = {t: t4[t] for _, t in S17_ROWS if t in t4}
    # ---- S11 (key 'table5': Table 5 of the earlier numbering) + complication + LY contrasts
    t5 = {}
    for x, y in PAIRS:
        t5[f'{x} - {y}'] = {k: paired(arms[x], arms[y], k) for k in ('colos', 'death', 'dx', 'comp', 'ly')}
    pd = [t5[k]['death']['p_two_sided'] for k in t5]
    for k, adj in zip(list(t5), holm(pd)):
        t5[k]['death']['p_holm'] = adj
    out['table5'] = t5
    out['holm_family'] = [f'{x} - {y}' for x, y in PAIRS]
    for x, y in (('dp_death_lam0.001561_q10y', 'q10y'), ('dp_death_lam0.00069_q5y', 'q5y')):
        t5.setdefault('extra', {})[f'{x} - {y} (comp, LY)'] = {k: paired(arms[x], arms[y], k) for k in ('comp', 'ly')}
    # ---- Table 3, first nine rows (the last six are Supplementary Table S28: dp.age75_arms)
    t3 = {}
    for x, y in TABLE3_PAIRS:
        if have(x, y):
            t3[f'{x} - {y}'] = {k: paired(arms[x], arms[y], k) for k in ('colos', 'death', 'dx', 'comp', 'ly')}
    out['table3'] = t3
    # ---- S5 (key 'table6') by true class
    thr = class_thresholds(CUTS)
    groups = {'low': (0,), 'mid': (1, 2), 'high': (3, 4, 5)}
    t6 = {}
    for t in ['none', 'q10y', 'q5y', 'dp_death_lam0.001561_q10y', 'dp_death_lam0.001561_obsclass']:
        row = {}
        for g, v in groups.items():
            N = D = X = C = 0
            for s in sorted(arms[t]):
                d = arms[t][s]
                cls = np.searchsorted(thr, d['risk'].astype(float), side='right')
                m = np.isin(cls, v); dy = d['death_year'].astype(int)
                N += m.sum(); D += (d['crc_death'] & (dy >= 40))[m].sum(); X += d['diagnosed'][m].sum(); C += d['n_policy_colo'][m].sum()
            row[g] = dict(n=int(N), colos=C / N, death=D / N * 1e5, dx=X / N * 1e5)
        t6[t] = row
    out['table6'] = t6
    # ---- Table 1A population definitions (engine side): the age-40 snapshot mask comes from the
    # quarterly-recorded 'none_qr' arm (same evaluation seeds and persons as 'none'; no colonoscopy
    # precedes age 50 in none / q10y / q5y), so it transfers person by person to the q10y / q5y arms.
    nhq = snapshot_masks(arms['none'], n_total)
    t1 = {}
    for t in ('none', 'q10y', 'q5y'):
        for mask_name in ('snapshot_q2_age40', 'death_year_ge41_and_undiagnosed_at_40'):
            N = D = X = C = 0
            for s in sorted(arms[t]):
                d = arms[t][s]; dy = d['death_year'].astype(int)
                if mask_name == 'snapshot_q2_age40':
                    m = nhq[s]
                    assert np.array_equal(d['risk'], arms['none'][s]['risk'])
                else:
                    m = (dy >= 41) & ((d['dx_year'] == 0) | (d['dx_year'] > 40))
                N += m.sum(); D += (d['crc_death'] & (dy >= 40))[m].sum(); X += d['diagnosed'][m].sum()
                C += d['n_policy_colo'][m].sum()
            t1[f'{t} | {mask_name}'] = dict(n=int(N), death=D / N * 1e5, dx=X / N * 1e5, colos=C / N)
    out['table1_engine'] = t1
    out['table1_mask_source'] = f"quarterly arm '{MASK_ARM}' (row 157 = start of Q2 of age 40), evaluation seeds"
    # model predictions for Table 1 (exact)
    from .validate import model_predictions
    pred, _ = model_predictions(os.path.join(RES, 'kernels_c6b.npz'))
    out['table1_model'] = {k: dict(death=v['death'] * 1e5, dx=v['inc'] * 1e5, colos=v['colos']) for k, v in pred.items()}
    # ---- events averted per colonoscopy: relative gain with a paired chunk bootstrap CI
    if a.bootstrap > 0:
        out['bootstrap'] = {f'{x} vs {y}': bootstrap_gain(arms, x, y, a.bootstrap) for x, y in BOOT_PAIRS}
    # ---- derived percentages used in the prose
    q10, q5, a10, a5 = t4['q10y'], t4['q5y'], t4['dp_death_lam0.001561_q10y'], t4['dp_death_lam0.00069_q5y']
    bf10, bf5 = t4['bestfixed_q10y_54_64_74'], t4['bestfixed_q5y_48_54_60_66_72_78']
    eff = lambda r: r['deaths_averted_per_1000_colos']; effx = lambda r: r['cases_averted_per_1000_colos']
    tm = out['table1_model']
    s11 = [t5[f'{x} - {y}']['death'] for x, y in PAIRS]
    s11a = [t5[f'{x} - {y}']['death'] for x, y in ADAPTIVE_PAIRS]
    snap = lambda t: t1[f'{t} | snapshot_q2_age40']
    prose = dict(
        colos_fewer_vs_q10y_pct=100 * (1 - a10['colos_per_person'] / q10['colos_per_person']),
        colos_fewer_vs_q5y_pct=100 * (1 - a5['colos_per_person'] / q5['colos_per_person']),
        colos_fewer_vs_bf10_pct=100 * (1 - a10['colos_per_person'] / bf10['colos_per_person']),
        colos_fewer_vs_bf5_pct=100 * (1 - a5['colos_per_person'] / bf5['colos_per_person']),
        mort_lower_vs_q10y_pct=100 * (1 - a10['crc_death_per_100k'] / q10['crc_death_per_100k']),
        inc_lower_vs_q10y_pct=100 * (1 - a10['incidence_per_100k'] / q10['incidence_per_100k']),
        mort_lower_vs_q5y_pct=100 * (1 - a5['crc_death_per_100k'] / q5['crc_death_per_100k']),
        inc_lower_vs_q5y_pct=100 * (1 - a5['incidence_per_100k'] / q5['incidence_per_100k']),
        eff_gain_vs_q10y_pct=100 * (eff(a10) / eff(q10) - 1), effx_gain_vs_q10y_pct=100 * (effx(a10) / effx(q10) - 1),
        eff_gain_vs_q5y_pct=100 * (eff(a5) / eff(q5) - 1), effx_gain_vs_q5y_pct=100 * (effx(a5) / effx(q5) - 1),
        bestfixed_share_of_adaptive_gain_pct=100 * (q10['crc_death_per_100k'] - bf10['crc_death_per_100k']) / (q10['crc_death_per_100k'] - a10['crc_death_per_100k']),
        # the same share from the paired contrasts (S11 rows 7 and 1), as quoted: "-37.0 of -118.1"
        bestfixed_share_of_adaptive_gain_paired_pct=100 * t5['bestfixed_q10y_54_64_74 - q10y']['death']['mean'] / t5['dp_death_lam0.001561_q10y - q10y']['death']['mean'],
        model_error_q5y_death_pct=100 * (tm['q5y']['death'] / snap('q5y')['death'] - 1),
        model_error_q10y_death_pct=100 * (tm['q10y']['death'] / snap('q10y')['death'] - 1),
        model_error_none_death_pct=100 * (tm['none']['death'] / snap('none')['death'] - 1),
        model_error_q5y_dx_pct=100 * (tm['q5y']['dx'] / snap('q5y')['dx'] - 1),
        model_error_q10y_dx_pct=100 * (tm['q10y']['dx'] / snap('q10y')['dx'] - 1),
        model_error_none_dx_pct=100 * (tm['none']['dx'] / snap('none')['dx'] - 1),
        engine_snapshot_death_reduction_q10y_pct=100 * (1 - snap('q10y')['death'] / snap('none')['death']),
        engine_snapshot_dx_reduction_q10y_pct=100 * (1 - snap('q10y')['dx'] / snap('none')['dx']),
        engine_snapshot_death_reduction_q5y_pct=100 * (1 - snap('q5y')['death'] / snap('none')['death']),
        engine_snapshot_dx_reduction_q5y_pct=100 * (1 - snap('q5y')['dx'] / snap('none')['dx']),
        model_error_none_death_vs_alive_undiagnosed_at_41_pct=100 * (tm['none']['death'] / t1['none | death_year_ge41_and_undiagnosed_at_40']['death'] - 1),
        s11_person_se_death_min=min(r['se_person'] for r in s11), s11_person_se_death_max=max(r['se_person'] for r in s11),
        s11_adaptive_person_se_death_min=min(r['se_person'] for r in s11a),
        s11_adaptive_person_se_death_max=max(r['se_person'] for r in s11a),
        s11_adaptive_min_ratio_to_se=min(r['ratio_to_se'] for r in s11a),
        s11_adaptive_max_p_holm=max(r['p_holm'] for r in s11a),
        comp_death_q10y=q10['comp_death_per_100k'], comp_death_adaptive_q10y=a10['comp_death_per_100k'],
        comp_death_q5y=q5['comp_death_per_100k'], comp_death_adaptive_q5y=a5['comp_death_per_100k'],
    )
    if 'q10y_surv' in t4:
        prose['q10y_surv_colos_more_than_adaptive_q10y_pct'] = 100 * (t4['q10y_surv']['colos_per_person'] / a10['colos_per_person'] - 1)
    for k in ('dp_death_lam0.00107_us', 'dp_death_lam0.001189_surv'):
        if k in t4 and 'us_q10y_surv' in t4:
            prose[f'{k}_colos_fewer_than_us_surv_pct'] = 100 * (1 - t4[k]['colos_per_person'] / t4['us_q10y_surv']['colos_per_person'])
    out['prose'] = prose
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1, default=float)
    # ---- markdown
    L = [f'# Engine tables recomputed from results/dp/runs ({n_chunks} chunks of 50 000 per arm, evaluation seeds)', '']
    if miss:
        L += [f'Dropped (missing chunks): {", ".join(sorted(miss))}', '']
    L += ['## Table 2 / Supplementary Table S17 (all arms)', '',
          '| arm | colos | CRC deaths /100k (SE) | CRC dx /100k (SE) | deaths averted /1000 colos | dx averted /1000 colos | comp deaths /100k (SE) | LY from 40 |',
          '|---|---|---|---|---|---|---|---|']
    for t, r in t4.items():
        L.append(f"| {t} | {r['colos_per_person']:.3f} | {r['crc_death_per_100k']:.1f} ({r['crc_death_se']:.1f}) | {r['incidence_per_100k']:.1f} ({r['incidence_se']:.1f}) | "
                 f"{r.get('deaths_averted_per_1000_colos', float('nan')):.2f} | {r.get('cases_averted_per_1000_colos', float('nan')):.2f} | "
                 f"{r['comp_death_per_100k']:.1f} ({r['comp_death_se']:.1f}) | {r['life_years_from40']:.3f} |")
    L += ['', '## Table 3 (paired, mean +- chunk SE per 100,000; first nine rows)', '',
          '| contrast | d colos | d deaths | d dx | d comp deaths | d LY /1000 |', '|---|---|---|---|---|---|']
    for k, v in t3.items():
        L.append(f"| {k} | {v['colos']['mean']:+.3f} | {v['death']['mean']:+.1f} +- {v['death']['se_chunk']:.1f} | "
                 f"{v['dx']['mean']:+.1f} +- {v['dx']['se_chunk']:.1f} | {v['comp']['mean']:+.1f} +- {v['comp']['se_chunk']:.1f} | "
                 f"{v['ly']['mean']:+.1f} +- {v['ly']['se_chunk']:.1f} |")
    L += ['', '## Supplementary Table S11 (paired; chunk SE, t(19) 95 % CI, person-level SE, Holm-adjusted p for the death contrasts)', '',
          '| contrast | d colos | d deaths: mean +- chunk SE [95 % CI] (person SE) | |d|/SE | p (Holm) | d dx: mean +- SE (person SE) | d comp deaths | d LY /1000 |',
          '|---|---|---|---|---|---|---|---|']
    for k, v in t5.items():
        if k == 'extra':
            continue
        d, x, c, ly = v['death'], v['dx'], v['comp'], v['ly']
        L.append(f"| {k} | {v['colos']['mean']:+.3f} | {d['mean']:+.1f} +- {d['se_chunk']:.1f} [{d['ci95_t'][0]:+.1f}, {d['ci95_t'][1]:+.1f}] ({d['se_person']:.1f}) | "
                 f"{d['ratio_to_se']:.1f} | {d['p_two_sided']:.1e} ({d['p_holm']:.1e}) | {x['mean']:+.1f} +- {x['se_chunk']:.1f} ({x['se_person']:.1f}) | "
                 f"{c['mean']:+.1f} +- {c['se_chunk']:.1f} | {ly['mean']:+.1f} +- {ly['se_chunk']:.1f} |")
    for k, v in t5.get('extra', {}).items():
        L.append(f"| {k} | | | | | | {v['comp']['mean']:+.1f} +- {v['comp']['se_chunk']:.1f} | {v['ly']['mean']:+.1f} +- {v['ly']['se_chunk']:.1f} |")
    if 'bootstrap' in out:
        L += ['', '## Relative gain in events averted per colonoscopy (paired chunk bootstrap)', '']
        for k, b in out['bootstrap'].items():
            L.append(f"- {k}: deaths {b['deaths']['gain_pct']:+.1f}% (95% CI {b['deaths']['ci95'][0]:.1f} to {b['deaths']['ci95'][1]:.1f}), "
                     f"diagnoses {b['diagnoses']['gain_pct']:+.1f}% (95% CI {b['diagnoses']['ci95'][0]:.1f} to {b['diagnoses']['ci95'][1]:.1f}); "
                     f"{b['n_chunks']} chunks, {b['n_resamples']} resamples")
    L += ['', '## Supplementary Table S5 (by true risk class; colos / deaths per 100k / dx per 100k)', '', '| arm | low | mid | high |', '|---|---|---|---|']
    for t, r in t6.items():
        L.append(f"| {t} | " + ' | '.join(f"{r[g]['colos']:.2f} / {r[g]['death']:.0f} / {r[g]['dx']:.0f}" for g in ('low', 'mid', 'high')) + ' |')
    L += ['', f"## Table 1A population definitions (engine; mask from the {out['table1_mask_source']})", '',
          '| arm | mask | n | CRC deaths /100k | CRC dx /100k |', '|---|---|---|---|---|']
    for k, r in t1.items():
        L.append(f"| {k.split(' | ')[0]} | {k.split(' | ')[1]} | {r['n']:,} | {r['death']:.1f} | {r['dx']:.1f} |")
    L += ['', 'Model (exact): ' + ', '.join(f"{k}: {v['death']:.1f} / {v['dx']:.1f}" for k, v in out['table1_model'].items()), '',
          '## Prose quantities', ''] + [f'- {k}: {v:.4g}' for k, v in prose.items()]
    md = os.path.splitext(a.out)[0] + '.md'
    with open(md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('saved', a.out, md)


if __name__ == '__main__':
    main()
