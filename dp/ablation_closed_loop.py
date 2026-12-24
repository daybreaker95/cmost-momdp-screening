"""Closed-loop ablation: policies solved on the abstractions of Table 1B and
executed in the engine (Supplementary Table S16 with its frontier list and
note, Figure S4, the "MOMDP on ablated abstractions" row of Table 4, and the
Section 6.4 paragraph "Abstraction error had a different consequence").

Abstractions (dp.ablate.VARIANTS, kernels results/dp/kernels_abl_<v>.npz):

  full          11 clinical states, (tau x last finding) memory, 6 risk classes
                (the proposed abstraction, re-estimated)
  pooled        polyp stages pooled to early/advanced
  nomem         no (tau, last finding) memory
  pooled_nomem  both coarsenings
  c3 / c1       3 or 1 latent risk classes

Steps

  --solve    each abstraction at lambda = 0.001561, cap 600 (dp.sweep.run_sweep,
             policy tag 'abl<v>' -> results/dp/policies/abl<v>_death_lam0.001561_sex{1,2}.npz,
             rounds 3 / rollouts 150). run_sweep also writes
             sweep_<tag>_death.json; that write is redirected to
             results/dp/ablation_closed_loop/ so the tracked results/dp/sweep_abl*_death.json
             files are left untouched.
  --run      engine arms on the evaluation persons (engine_runner.BASE_SEED + 1000 i):
             'abl_<v>_lam0.001561' for the six abstractions and the proposed model's
             cap-600 lambda-grid policies 'c6b_death_lam<l>' (policies/c6b_death_lam<l>_sex{1,2}.npz,
             written by dp.run_pipeline --steps sweep). The 200,000-person grid uses the
             same tags and the first 4 of the same 20 chunk seeds, so --n 1000000 only
             adds chunks 5-20. --with-refs also runs the reference arms (none, q10y,
             q5y, headline, none_qr) if the queues have not produced them.
  --analyse  -> results/dp/eval_ablation_closed_loop_n<n>.{json,md}

--check-old-seeds re-runs arms on the seeds of the estimation cohorts
(results/dp/runs/oldseed_check/<tag>) for one purpose only: to confirm that the
kernels and solver settings reproduce the policies first reported (on those
seeds, with other code). Nothing from that directory enters a result file.

python -m dp.ablation_closed_loop --solve --workers 2
python -m dp.ablation_closed_loop --run --n 1000000 --workers 6
python -m dp.ablation_closed_loop --analyse --n 1000000
python -m dp.ablation_closed_loop --check-old-seeds --run --n 1000000 --workers 6
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from scipy import stats

from .common import RES, MAP18_TO_CLIN
from . import engine_runner as ER

LAM = 0.001561
LAM_PER_100K = LAM * 1e5            # objective units: CRC deaths per 100,000 + LAM_PER_100K x colonoscopies/person
FRAC_FEMALE = 0.5
VARIANTS = ['full', 'pooled', 'nomem', 'pooled_nomem', 'c3', 'c1']          # row order of Table S16
LABELS = {
    'full': '11 states, memory, 6 classes (proposed, re-estimated)',
    'pooled': 'Polyp stages pooled',
    'nomem': 'No (tau, last finding) memory',
    'pooled_nomem': 'Pooled stages and no memory',
    'c3': '3 risk classes',
    'c1': '1 risk class',
}
FIG_S4_NAMES = {'full': 'proposed', 'pooled': 'pooled stages', 'nomem': 'no memory',
                'pooled_nomem': 'pooled + no memory', 'c3': '3 classes', 'c1': '1 class'}
FRONTIER_LAMS = [0.003534, 0.002691, 0.00205, 0.001561, 0.001189, 0.000905]
SOLVE_DEFAULTS = dict(cap=600, rounds=3, rollouts=150, workers=2)
SWEEP_OUT = os.path.join(RES, 'ablation_closed_loop')                         # redirected sweep_*.json
POL = os.path.join(RES, 'policies')
HEADLINE = 'dp_death_lam0.001561_q10y'
REFS = {
    'none': {'kind': 'none'},
    'q10y': {'kind': 'fixed', 'ages': [50, 60, 70]},
    'q5y': {'kind': 'fixed', 'ages': [50, 55, 60, 65, 70, 75]},
    HEADLINE: dict(kind='policy', policy_male=os.path.join(POL, 'c6bhi_death_lam0.001561_sex1.npz'),
                   policy_female=os.path.join(POL, 'c6bhi_death_lam0.001561_sex2.npz'), observed_class=False),
}
QR_TAG = 'none_qr'
SNAPSHOT_ROW = 157                   # start of the second quarter of age 40 (the age-40 decision)
CHUNK = 50_000

# values first reported for the estimation-seed persons (colonoscopies/person, CRC deaths per 100,000),
# used by --check-old-seeds only
REPORTED_OLD_SEEDS = {
    'abl_full_lam0.001561': (2.384, 893.1), 'abl_pooled_lam0.001561': (2.123, 941.4),
    'abl_nomem_lam0.001561': (2.069, 919.1), 'abl_pooled_nomem_lam0.001561': (2.055, 907.8),
    'abl_c3_lam0.001561': (2.429, 903.1), 'abl_c1_lam0.001561': (2.456, 895.0),
    # frontier list under Table S16 (optional: --arms c6b_death_lam...)
    'c6b_death_lam0.002691': (1.809, 977.7), 'c6b_death_lam0.00205': (1.962, 946.3),
    'c6b_death_lam0.001561': (2.281, 895.9), 'c6b_death_lam0.001189': (2.875, 813.0),
    'c6b_death_lam0.000905': (3.723, 752.6),
}


# ---------------------------------------------------------------------------
# tags, policy files, arms
# ---------------------------------------------------------------------------
def kernels_of(v):
    return os.path.join(RES, f'kernels_abl_{v}.npz')


def abl_tag(v):
    return f'abl_{v}_lam{LAM:g}'


def front_tag(lam):
    return f'c6b_death_lam{lam:.6g}'


def policy_files(ptag, lam):
    from .sweep import policy_path
    return policy_path('death', lam, 1, ptag), policy_path('death', lam, 2, ptag)


def policy_arm(ptag, lam):
    m, f = policy_files(ptag, lam)
    return dict(kind='policy', policy_male=m, policy_female=f, observed_class=False)


def arms_all():
    arms = {abl_tag(v): policy_arm(f'abl{v}', LAM) for v in VARIANTS}
    arms.update({front_tag(l): policy_arm('c6b', l) for l in FRONTIER_LAMS})
    return arms


def ref_arms():
    a = dict(REFS)
    a[QR_TAG] = {'kind': 'none'}
    return a


def run_tag(tag, old=False):
    return ('oldseed_check/' if old else '') + tag


def jobs_for(tag, arm, n_total, old=False):
    n_chunks = int(np.ceil(n_total / CHUNK))
    seeds = ER.estimation_chunk_seeds(n_chunks) if old else None       # None -> evaluation seeds
    kw = {'quarterly': True} if tag == QR_TAG else {}
    jobs = ER.job_list(arm, run_tag(tag, old), n_total, CHUNK, seeds=seeds, **kw)
    if not old:
        ER.assert_eval_seeds_disjoint([j['seed'] for j in jobs])
    return jobs


def paths_of(tag, n_total, old=False):
    return [j['out_path'] for j in jobs_for(tag, {'kind': 'none'}, n_total, old)]


# ---------------------------------------------------------------------------
# --solve
# ---------------------------------------------------------------------------
def solve(variants, workers, cap, rounds, rollouts, force=False):
    from . import sweep as SW
    os.makedirs(SWEEP_OUT, exist_ok=True)
    res_saved = SW.RES
    SW.RES = SWEEP_OUT          # run_sweep writes sweep_<tag>_<obj>.json under sweep.RES; policies go to sweep.POL_DIR
    try:
        for v in variants:
            k = kernels_of(v)
            if not os.path.exists(k):
                raise FileNotFoundError(k)
            print(f'[solve] abl{v}: {k} lam={LAM} cap={cap} rounds={rounds} rollouts={rollouts}', flush=True)
            SW.run_sweep(k, 'death', lams=[LAM], tag=f'abl{v}', workers=workers, cap=cap, rounds=rounds,
                         rollouts=rollouts, force=force)
    finally:
        SW.RES = res_saved


# ---------------------------------------------------------------------------
# --run
# ---------------------------------------------------------------------------
def run(tags, n_total, workers, old=False, with_refs=False):
    arms = arms_all()
    arms.update(ref_arms())
    if with_refs and not old:
        tags = list(tags) + [t for t in ref_arms() if t not in tags]
    jobs = []
    for t in tags:
        arm = arms[t]
        if arm['kind'] == 'policy':
            miss = [p for p in (arm['policy_male'], arm['policy_female']) if not os.path.exists(p)]
            if miss:
                raise FileNotFoundError(f'{t}: policy file(s) missing {miss} (run --solve / the c6b sweep first)')
        jobs += jobs_for(t, arm, n_total, old)
    todo = [j for j in jobs if not os.path.exists(j['out_path'])]
    print(f'[ablation closed loop{" old-seed check" if old else ""}] {len(tags)} arms, '
          f'{len(jobs) - len(todo)} chunks cached, {len(todo)} to run, workers={workers}', flush=True)
    t0 = time.time()
    ER.run_jobs(todo, workers=workers)
    print(f'done ({time.time() - t0:.0f}s)', flush=True)


# ---------------------------------------------------------------------------
# loading and statistics
# ---------------------------------------------------------------------------
KEYS = ('death_year', 'crc_death', 'comp_death', 'diagnosed', 'n_policy_colo', 'risk', 'sex')


def load_light(path):
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in KEYS}
    d['summary'] = json.loads(str(z['summary']))
    return d


def load_arm(tag, n_total, old=False):
    P = paths_of(tag, n_total, old)
    miss = [p for p in P if not os.path.exists(p)]
    if miss:
        raise FileNotFoundError(f'{tag}: {len(miss)} of {len(P)} chunks missing, e.g. {miss[0]}')
    out = {}
    for p in P:
        d = load_light(p)
        out[int(d['summary']['seed'])] = d
    return out


def snapshot_masks(n_total):
    """Persons alive and undiagnosed at the age-40 decision snapshot, per seed,
    from the quarterly-recorded never-screened arm on the same persons."""
    masks = {}
    for p in paths_of(QR_TAG, n_total):
        if not os.path.exists(p):
            raise FileNotFoundError(f'{QR_TAG}: missing {p}')
        z = np.load(p, allow_pickle=True)
        masks[int(json.loads(str(z['summary']))['seed'])] = (MAP18_TO_CLIN[z['qr'][SNAPSHOT_ROW]] >= 0, z['risk'])
    return masks


def per_chunk(d):
    dy = d['death_year'].astype(int)
    n = len(dy)
    return dict(death=(d['crc_death'] & (dy >= 40)).sum() / n * 1e5, comp=(d['comp_death'] & (dy >= 40)).sum() / n * 1e5,
                dx=d['diagnosed'].sum() / n * 1e5, colos=d['n_policy_colo'].sum() / n,
                ly=np.maximum(dy - 1 - 40, 0).sum() / n * 1e3)


def person_vec(d, key):
    dy = d['death_year'].astype(int)
    return {'death': (d['crc_death'] & (dy >= 40)).astype(float) * 1e5,
            'comp': (d['comp_death'] & (dy >= 40)).astype(float) * 1e5,
            'dx': d['diagnosed'].astype(float) * 1e5,
            'colos': d['n_policy_colo'].astype(float),
            'ly': np.maximum(dy - 1 - 40, 0).astype(float) * 1e3}[key]


def lin_stats(terms, kc):
    """Chunk-paired statistics of sum_i c_i * sum_k kc[k] * outcome_k(arm_i).
    terms: list of (arm dict seed -> chunk, coefficient); kc: outcome -> weight.
    Mean, chunk-level SE (ddof = 1), t interval and p; person-level SE."""
    seeds = sorted(set.intersection(*[set(A) for A, _ in terms]))
    pcs = {id(A): {s: per_chunk(A[s]) for s in seeds} for A, _ in terms}
    dc = np.array([sum(c * sum(w * pcs[id(A)][s][k] for k, w in kc.items()) for A, c in terms) for s in seeds])
    pv = np.concatenate([sum(c * sum(w * person_vec(A[s], k) for k, w in kc.items()) for A, c in terms) for s in seeds])
    k = len(dc)
    se = float(dc.std(ddof=1) / np.sqrt(k)) if k > 1 else float('nan')
    tcrit = stats.t.ppf(0.975, k - 1) if k > 1 else float('nan')
    t = float(dc.mean() / se) if se and se > 0 else float('inf')
    return dict(mean=float(dc.mean()), se_chunk=se, n_chunks=k,
                ci95_t=[float(dc.mean() - tcrit * se), float(dc.mean() + tcrit * se)],
                t=t, p_two_sided=float(2 * stats.t.sf(abs(t), k - 1)) if k > 1 else float('nan'),
                se_person=float(pv.std(ddof=1) / np.sqrt(len(pv))), n_persons=int(len(pv)))


def paired(A, B, keys=('colos', 'death', 'dx', 'comp', 'ly')):
    return {k: lin_stats([(A, 1.0), (B, -1.0)], {k: 1.0}) for k in keys}


def arm_rates(A):
    """All-person rates (per 100,000; colonoscopies per person; life-years per 1000 from 40) with chunk SE."""
    seeds = sorted(A)
    pcs = [per_chunk(A[s]) for s in seeds]
    ns = np.array([len(A[s]['death_year']) for s in seeds], float)
    out = dict(n=int(ns.sum()), n_chunks=len(seeds))
    for k in ('death', 'dx', 'colos', 'comp', 'ly'):
        v = np.array([p[k] for p in pcs])
        out[k] = float((v * ns).sum() / ns.sum())
        out[k + '_se'] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float('nan')
    return out


def masked_rates(A, masks):
    """Rates on persons alive and undiagnosed at the age-40 decision snapshot."""
    N = D = X = C = 0
    per = []
    for s in sorted(A):
        m, risk = masks[s]
        d = A[s]
        assert np.array_equal(d['risk'], risk), f'persons differ from {QR_TAG} at seed {s}'
        dy = d['death_year'].astype(int)
        n = int(m.sum()); dd = int((d['crc_death'] & (dy >= 40))[m].sum()); xx = int(d['diagnosed'][m].sum())
        cc = int(d['n_policy_colo'][m].sum())
        N += n; D += dd; X += xx; C += cc
        per.append((dd / n * 1e5, xx / n * 1e5, cc / n))
    per = np.array(per)
    se = per.std(axis=0, ddof=1) / np.sqrt(len(per)) if len(per) > 1 else np.full(3, np.nan)
    return dict(n=int(N), n_chunks=len(per), death=D / N * 1e5, dx=X / N * 1e5, colos=C / N,
                death_se=float(se[0]), dx_se=float(se[1]), colos_se=float(se[2]))


def policy_prediction(male, female):
    """Exact in-model prediction of a solved policy, stored by the solver in
    meta['eval'] (per person alive and undiagnosed at the age-40 decision),
    pooled over sexes with frac_female = 0.5; deaths/diagnoses per 100,000."""
    ev = []
    for p in (male, female):
        meta = json.loads(str(np.load(p, allow_pickle=True)['meta']))
        ev.append(meta['eval'])
    pool = {k: (1 - FRAC_FEMALE) * ev[0][k] + FRAC_FEMALE * ev[1][k] for k in ('death', 'inc', 'colos', 'comp', 'ly')}
    return dict(death=pool['death'] * 1e5, dx=pool['inc'] * 1e5, colos=pool['colos'],
                comp=pool['comp'] * 1e5, ly=pool['ly'], meta_files=[male, female])


def forecast(pred, eng):
    return dict(model_death=pred['death'], engine_death=eng['death'], engine_death_se=eng['death_se'],
                error_death=pred['death'] - eng['death'], error_death_pct=100 * (pred['death'] / eng['death'] - 1),
                model_dx=pred['dx'], engine_dx=eng['dx'], error_dx=pred['dx'] - eng['dx'],
                model_colos=pred['colos'], engine_colos=eng['colos'], error_colos=pred['colos'] - eng['colos'],
                n_engine=eng['n'])


REDUCTIONS = [('q10y', 'death'), ('q10y', 'dx'), ('q5y', 'death'), ('q5y', 'dx')]
RED_NAMES = ['10-yearly death reduction', '10-yearly incidence reduction', '5-yearly death reduction',
             '5-yearly incidence reduction']


def reductions(r):
    """Percentage reductions vs no screening (r[s][k] per 100,000 or as probabilities)."""
    return [100 * (1 - r[s][k] / r['none'][k]) for s, k in REDUCTIONS]


def variant_predictions_from_json():
    """dp.ablate predictions (results/dp/ablation.json), checked against the kernels on disk."""
    d = json.load(open(os.path.join(RES, 'ablation.json')))
    out = {}
    for v in VARIANTS:
        p = d['variants'][v]
        out[v] = {s: dict(death=p[s]['death'] * 1e5, dx=p[s]['inc'] * 1e5, colos=p[s]['colos']) for s in p}
    return out


def variant_predictions_from_kernels():
    from .ablate import predict
    out = {}
    for v in VARIANTS:
        p = predict(kernels_of(v), FRAC_FEMALE)
        out[v] = {s: dict(death=p[s]['death'] * 1e5, dx=p[s]['inc'] * 1e5, colos=p[s]['colos']) for s in p}
    return out


# ---------------------------------------------------------------------------
# --analyse
# ---------------------------------------------------------------------------
def frontier_interp(front, v_colos):
    """Bracketing pair of frontier arms (sorted by 1M-person mean volume) and
    the interpolation weight w on the upper-volume arm."""
    pts = sorted(front.items(), key=lambda kv: kv[1]['colos'])
    xs = [p[1]['colos'] for p in pts]
    i = int(np.searchsorted(xs, v_colos))
    extrap = i == 0 or i == len(xs)
    i = min(max(i, 1), len(xs) - 1)
    lo, hi = pts[i - 1], pts[i]
    w = (v_colos - lo[1]['colos']) / (hi[1]['colos'] - lo[1]['colos'])
    return lo[0], hi[0], float(w), bool(extrap)


def analyse(n_total, out_dir=RES, check_kernels=True):
    t0 = time.time()
    tags = [abl_tag(v) for v in VARIANTS] + [front_tag(l) for l in FRONTIER_LAMS] + list(REFS)
    A = {}
    for t in tags:
        try:
            A[t] = load_arm(t, n_total)
        except FileNotFoundError as e:
            if t.startswith('c6b_death_lam'):
                print(f'  frontier arm skipped: {e}'); continue
            raise
    masks = snapshot_masks(n_total)
    s0 = sorted(A['none'])[0]
    for t in A:
        assert sorted(A[t]) == sorted(A['none']), f'{t}: seeds differ'
        assert np.array_equal(A[t][s0]['risk'], A['none'][s0]['risk']), f'{t}: persons differ'
    rates = {t: arm_rates(A[t]) for t in A}
    ftags = [front_tag(l) for l in FRONTIER_LAMS if front_tag(l) in A]
    front = {t: rates[t] for t in ftags}
    out = dict(n=n_total, lam=LAM, cap=600, seeds='evaluation (engine_runner.BASE_SEED + 1000 i)',
               objective_units='CRC deaths per 100,000 + lambda x 1e5 x colonoscopies per person',
               arms={t: dict(rates[t], label=LABELS.get(t[4:-len(f'_lam{LAM:g}')], t)) for t in A})

    # ---- frontier list
    out['frontier'] = [dict(tag=t, lam=float(t.split('lam')[1]), colos=rates[t]['colos'], death=rates[t]['death'],
                            death_se=rates[t]['death_se'], dx=rates[t]['dx']) for t in ftags]

    # ---- engine reference on the age-40 snapshot population (Table 1B "Engine (truth)")
    eng = {s: masked_rates(A[s], masks) for s in ('none', 'q10y', 'q5y')}
    eng_red = reductions(eng)
    out['engine_reference_snapshot'] = dict(arms=eng, reductions_pct=dict(zip(RED_NAMES, eng_red)),
                                            mask=f'{QR_TAG}: MAP18_TO_CLIN[qr[{SNAPSHOT_ROW}]] >= 0')

    # ---- prediction error column (Table 1B / S16)
    predj = variant_predictions_from_json()
    if check_kernels:
        predk = variant_predictions_from_kernels()
        dev = max(abs(predj[v][s][k] - predk[v][s][k]) for v in VARIANTS for s in predj[v] for k in ('death', 'dx'))
        out['ablation_json_vs_kernels_max_abs_diff_per_100k'] = float(dev)
        if dev > 0.05:
            print(f'  WARNING: ablation.json differs from the kernels on disk by up to {dev:.2f} per 100,000; '
                  f'using the kernels')
            predj = predk
    pe = {}
    for v in VARIANTS:
        red = reductions(predj[v])
        err = [r - e for r, e in zip(red, eng_red)]
        pe[v] = dict(predictions_per_100k=predj[v], reductions_pct=dict(zip(RED_NAMES, red)),
                     errors_pp=dict(zip(RED_NAMES, err)), mae_pp=float(np.mean(np.abs(err))),
                     max_abs_error_pp=float(np.max(np.abs(err))))
    out['prediction_error'] = pe

    # ---- contrasts, regrets, frontier deltas, forecasts
    full = A[abl_tag('full')]
    rows = {}
    for v in VARIANTS:
        t = abl_tag(v)
        a = A[t]
        r = dict(label=LABELS[v], tag=t, colos=rates[t]['colos'], death=rates[t]['death'], death_se=rates[t]['death_se'],
                 dx=rates[t]['dx'], prediction_error_pp=pe[v]['mae_pp'])
        r['vs_q10y'] = paired(a, A['q10y'])
        r['vs_headline'] = paired(a, A[HEADLINE])
        r['vs_full'] = paired(a, full) if v != 'full' else None
        r['regret'] = (lin_stats([(a, 1.0), (full, -1.0)], {'death': 1.0, 'colos': LAM_PER_100K})
                       if v != 'full' else None)
        if len(front) >= 2:
            lo, hi, w, ex = frontier_interp(front, rates[t]['colos'])
            terms = [(a, 1.0), (A[lo], -(1 - w)), (A[hi], -w)]
            r['delta_frontier'] = dict(lo=lo, hi=hi, w_hi=w, extrapolated=ex,
                                       frontier_death_at_volume=(1 - w) * rates[lo]['death'] + w * rates[hi]['death'],
                                       death=lin_stats(terms, {'death': 1.0}),
                                       colos_residual=lin_stats(terms, {'colos': 1.0}))
        pf = policy_files(f'abl{v}', LAM)
        if all(os.path.exists(p) for p in pf):
            pred = policy_prediction(*pf)
            r['forecast'] = forecast(pred, masked_rates(a, masks))
        else:
            r['forecast'] = None
            print(f'  {v}: policy files missing, no forecast')
        rows[v] = r
    # delta-vs-frontier differences against the re-estimated proposed abstraction (same frontier terms)
    if len(front) >= 2:
        df = rows['full']['delta_frontier']
        for v in VARIANTS[1:]:
            dv = rows[v]['delta_frontier']
            terms = [(A[abl_tag(v)], 1.0), (A[dv['lo']], -(1 - dv['w_hi'])), (A[dv['hi']], -dv['w_hi']),
                     (full, -1.0), (A[df['lo']], 1 - df['w_hi']), (A[df['hi']], df['w_hi'])]
            # merge repeated arms (same frontier arm on both sides)
            merged = {}
            for arr, c in terms:
                merged.setdefault(id(arr), [arr, 0.0])[1] += c
            rows[v]['delta_frontier_minus_full'] = lin_stats([(arr, c) for arr, c in merged.values() if c != 0],
                                                             {'death': 1.0})
    out['table_s16'] = rows

    # ---- deployed model: headline policy and fixed schedules (forecast on the snapshot population)
    from .validate import model_predictions
    mp, _ = model_predictions(os.path.join(RES, 'kernels_c6b.npz'), FRAC_FEMALE)
    dep = {}
    dep[HEADLINE] = forecast(policy_prediction(REFS[HEADLINE]['policy_male'], REFS[HEADLINE]['policy_female']),
                             masked_rates(A[HEADLINE], masks))
    for s in ('none', 'q10y', 'q5y'):
        dep[s] = forecast(dict(death=mp[s]['death'] * 1e5, dx=mp[s]['inc'] * 1e5, colos=mp[s]['colos']), eng[s])
    out['deployed_model_forecast'] = dep
    # re-estimation reproducibility (Section 6.3: "the proposed abstraction estimated this way predicts
    # mortality within 1.5% (10-yearly) and 2.4% (5-yearly) of the deployed kernels"); in-model only
    out['reestimation_reproducibility'] = {
        s: dict(full_death=predj['full'][s]['death'], deployed_death=mp[s]['death'] * 1e5,
                rel_diff_death_pct=100 * (predj['full'][s]['death'] / (mp[s]['death'] * 1e5) - 1),
                full_dx=predj['full'][s]['dx'], deployed_dx=mp[s]['inc'] * 1e5,
                rel_diff_dx_pct=100 * (predj['full'][s]['dx'] / (mp[s]['inc'] * 1e5) - 1))
        for s in ('none', 'q10y', 'q5y')}
    same = all(abs(out['reestimation_reproducibility'][s]['rel_diff_death_pct']) < 1e-6 for s in ('none', 'q10y', 'q5y'))
    out['reestimation_reproducibility']['full_kernels_predict_as_deployed'] = bool(same)
    if same:
        print('  WARNING: kernels_abl_full.npz predicts exactly as the deployed kernels_c6b.npz, i.e. it is NOT a '
              're-estimation; the manuscript\'s re-estimated proposed abstraction (Table 1B 47.1/42.9/62.2/55.2) '
              'is not on disk, so its S16 row measures solver settings only, not re-estimation reproducibility')

    # ---- Table 4 row (5 ablated variants vs the headline MOMDP policy)
    five = VARIANTS[1:]
    vh = {v: rows[v]['vs_headline'] for v in five}
    out['table4_row'] = dict(
        variants=five, colos_range=[min(rows[v]['colos'] for v in five), max(rows[v]['colos'] for v in five)],
        deaths_range=[min(rows[v]['death'] for v in five), max(rows[v]['death'] for v in five)],
        delta_deaths_vs_headline_range=[min(vh[v]['death']['mean'] for v in five), max(vh[v]['death']['mean'] for v in five)],
        delta_colos_vs_headline_range=[min(vh[v]['colos']['mean'] for v in five), max(vh[v]['colos']['mean'] for v in five)],
        per_variant={v: dict(death=vh[v]['death'], colos=vh[v]['colos']) for v in five},
        headline=dict(colos=rates[HEADLINE]['colos'], death=rates[HEADLINE]['death']),
        note="'Simulated lives for optimisation' (4.0 M) is the size of the estimation cohorts, not computed here")

    # ---- prose quantities (Section 6.4)
    beat = {v: -rows[v]['vs_q10y']['death']['mean'] for v in VARIANTS}
    fewer = {v: -rows[v]['vs_q10y']['colos']['mean'] for v in VARIANTS}
    prose = dict(
        deaths_fewer_than_q10y_range=[min(beat.values()), max(beat.values())],
        colos_fewer_than_q10y_all_positive=bool(all(x > 0 for x in fewer.values())),
        memoryless_minus_full_colos={v: rows[v]['vs_full']['colos']['mean'] for v in ('nomem', 'pooled_nomem')},
        memoryless_minus_full_deaths={v: rows[v]['vs_full']['death']['mean'] for v in ('nomem', 'pooled_nomem')},
        memoryless_regret={v: rows[v]['regret'] for v in ('nomem', 'pooled_nomem')},
    )
    if len(front) >= 2:
        dfm = {v: rows[v]['delta_frontier']['death']['mean'] for v in VARIANTS}
        prose.update(
            max_abs_delta_frontier=max(abs(x) for x in dfm.values()),
            delta_frontier_range=[min(dfm.values()), max(dfm.values())],
            delta_frontier_range_five_ablated=[min(dfm[v] for v in VARIANTS[1:]), max(dfm[v] for v in VARIANTS[1:])],
            class_variants_minus_full_delta={v: dfm[v] - dfm['full'] for v in ('c1', 'c3')},
            class_variants_minus_full_delta_paired={v: rows[v]['delta_frontier_minus_full'] for v in ('c1', 'c3')},
            ordering_by_prediction_error=sorted(VARIANTS, key=lambda v: pe[v]['mae_pp']),
            ordering_by_delta_frontier=sorted(VARIANTS, key=lambda v: dfm[v]),
            spearman_prediction_error_vs_delta=float(stats.spearmanr([pe[v]['mae_pp'] for v in VARIANTS],
                                                                     [dfm[v] for v in VARIANTS])[0]))
    fc = {v: rows[v]['forecast'] for v in VARIANTS if rows[v]['forecast']}
    prose.update(
        forecast_error_death={v: f['error_death'] for v, f in fc.items()},
        forecast_error_death_pct={v: f['error_death_pct'] for v, f in fc.items()},
        headline_forecast=dict(model=dep[HEADLINE]['model_death'], engine=dep[HEADLINE]['engine_death'],
                               optimism_pct=-dep[HEADLINE]['error_death_pct']),
        q10y_forecast_error_pct=dep['q10y']['error_death_pct'])
    out['prose'] = prose

    # ---- Figure S4 rows: (name, prediction error, deaths minus frontier, its SE, forecast error)
    if len(front) >= 2:
        out['figure_s4_rows'] = [
            [FIG_S4_NAMES[v], round(pe[v]['mae_pp'], 2), round(rows[v]['delta_frontier']['death']['mean'], 1),
             round(rows[v]['delta_frontier']['death']['se_chunk'], 1),
             int(round(rows[v]['forecast']['error_death'])) if rows[v]['forecast'] else None] for v in VARIANTS]

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'eval_ablation_closed_loop_n{n_total}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, default=float)
    md = path.replace('.json', '.md')
    L = markdown(out)
    with open(md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print(f'saved {path} {md} ({time.time() - t0:.0f}s)')
    return out


def _pm(s, d=1):
    return f"{s['mean']:+.{d}f} +- {s['se_chunk']:.{d}f}" if s else '(reference)'


def markdown(out):
    rows = out['table_s16']
    L = [f"# Closed-loop ablation (lambda = {out['lam']}, cap 600; engine, n = {out['n']:,} paired, evaluation persons)", '',
         '## Supplementary Table S16', '',
         '| abstraction | prediction error (pp) | colos/person | CRC deaths/100k | delta vs frontier (mean +- SE) | '
         'regret at fixed lambda (mean +- SE) | forecast error |', '|---|---|---|---|---|---|---|']
    for v, r in rows.items():
        dfr = r.get('delta_frontier')
        fe = r['forecast']['error_death'] if r['forecast'] else float('nan')
        L.append(f"| {r['label']} | {r['prediction_error_pp']:.2f} | {r['colos']:.3f} | {r['death']:.1f} | "
                 f"{_pm(dfr['death']) if dfr else 'n/a'}{' (extrapolated)' if dfr and dfr['extrapolated'] else ''} | "
                 f"{_pm(r['regret'])} | {fe:+.0f} |")
    L += ['', 'Frontier policies on the same persons (cap 600): ' + '; '.join(
        f"lambda = {f['lam']:g}, {f['colos']:.3f} colonoscopies, {f['death']:.1f} deaths" for f in out['frontier']), '',
          'Interpolation brackets: ' + '; '.join(
              f"{v}: {r['delta_frontier']['lo']} / {r['delta_frontier']['hi']} (w = {r['delta_frontier']['w_hi']:.3f}, "
              f"frontier {r['delta_frontier']['frontier_death_at_volume']:.1f})" for v, r in rows.items() if r.get('delta_frontier')),
          '', '## Contrasts (chunk-paired mean +- SE)', '',
          '| abstraction | d deaths vs q10y | d colos vs q10y | d deaths vs headline | d colos vs headline | '
          'd deaths vs full | d colos vs full | delta-frontier minus full |', '|---|---|---|---|---|---|---|---|']
    for v, r in rows.items():
        vf = r['vs_full']
        L.append(f"| {v} | {_pm(r['vs_q10y']['death'])} | {_pm(r['vs_q10y']['colos'], 3)} | {_pm(r['vs_headline']['death'])} | "
                 f"{_pm(r['vs_headline']['colos'], 3)} | {_pm(vf['death']) if vf else '-'} | {_pm(vf['colos'], 3) if vf else '-'} | "
                 f"{_pm(r.get('delta_frontier_minus_full')) if r.get('delta_frontier_minus_full') else '-'} |")
    L += ['', '## Forecasts (per 100,000 alive and undiagnosed at the age-40 decision; model pooled 50/50 by sex)', '',
          '| policy | model deaths | engine deaths (SE) | error | error % | model colos | engine colos |', '|---|---|---|---|---|---|---|']
    fl = [(v, r['forecast']) for v, r in rows.items() if r['forecast']] + list(out['deployed_model_forecast'].items())
    for name, f in fl:
        L.append(f"| {name} | {f['model_death']:.1f} | {f['engine_death']:.1f} ({f['engine_death_se']:.1f}) | "
                 f"{f['error_death']:+.1f} | {f['error_death_pct']:+.1f}% | {f['model_colos']:.3f} | {f['engine_colos']:.3f} |")
    er = out['engine_reference_snapshot']
    L += ['', f"## Table 1B (reductions vs no screening, %; engine on the snapshot population, n = {er['arms']['none']['n']:,})", '',
          '| model | ' + ' | '.join(RED_NAMES) + ' | MAE (pp) | max error (pp) |', '|---|---|---|---|---|---|---|',
          '| Engine (truth) | ' + ' | '.join(f'{x:.1f}' for x in er['reductions_pct'].values()) + ' | | |']
    for v, p in out['prediction_error'].items():
        L.append(f"| {LABELS[v]} | " + ' | '.join(f'{x:.1f}' for x in p['reductions_pct'].values())
                 + f" | {p['mae_pp']:.2f} | {p['max_abs_error_pp']:.2f} |")
    L += ['', 'Engine snapshot rates: ' + ', '.join(f"{s} {r['death']:.1f} deaths / {r['dx']:.1f} dx" for s, r in er['arms'].items())]
    rr = out['reestimation_reproducibility']
    L += ['', 'Re-estimated proposed abstraction vs deployed kernels (in-model CRC deaths, rel. diff): '
          + ', '.join(f"{s} {rr[s]['rel_diff_death_pct']:+.2f}%" for s in ('none', 'q10y', 'q5y'))
          + ('  [kernels_abl_full predicts exactly as kernels_c6b: not a re-estimation]'
             if rr['full_kernels_predict_as_deployed'] else '')]
    t4 = out['table4_row']
    L += ['', '## Table 4 row (5 ablated variants)', '',
          f"colos {t4['colos_range'][0]:.2f}--{t4['colos_range'][1]:.2f}; deaths {t4['deaths_range'][0]:.0f}--{t4['deaths_range'][1]:.0f}; "
          f"d deaths vs headline {t4['delta_deaths_vs_headline_range'][0]:+.1f} to {t4['delta_deaths_vs_headline_range'][1]:+.1f} "
          f"(d colos {t4['delta_colos_vs_headline_range'][0]:+.2f} to {t4['delta_colos_vs_headline_range'][1]:+.2f}); "
          f"headline {t4['headline']['colos']:.3f} / {t4['headline']['death']:.1f}", '', '## Prose quantities', '']
    for k, v in out['prose'].items():
        L.append(f'- {k}: {json.dumps(v, default=float)}')
    if 'figure_s4_rows' in out:
        L += ['', '## Figure S4 rows (name, prediction error, delta vs frontier, SE, forecast error)', '']
        L += [f'- {r}' for r in out['figure_s4_rows']]
    return L


# ---------------------------------------------------------------------------
# --check-old-seeds
# ---------------------------------------------------------------------------
def check_old_seeds(tags, n_total):
    ok = True
    for t in tags:
        rep = REPORTED_OLD_SEEDS.get(t)
        P = paths_of(t, n_total, old=True)
        if not all(os.path.exists(p) for p in P):
            print(f'  {t}: not run'); ok = False; continue
        r = ER.aggregate(P)
        good = rep is not None and abs(r['colos_per_person'] - rep[0]) < 0.0006 and abs(r['crc_death_per_100k'] - rep[1]) < 0.051
        print(f"  {t:32s} colos {r['colos_per_person']:.3f} deaths {r['crc_death_per_100k']:.1f} "
              f"(reported {rep[0] if rep else '-'} / {rep[1] if rep else '-'})  {'OK' if good else 'MISMATCH'}")
        ok = ok and good
    print('old-seed check:', 'all reproduced' if ok else 'NOT reproduced')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--solve', action='store_true')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--check-old-seeds', action='store_true',
                    help='run/compare on the estimation seeds to verify the implementation (not a result)')
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--arms', default=None, help='comma-separated arm tags for --run / --check-old-seeds '
                    '(default: abstraction + frontier arms; abstraction arms only for --check-old-seeds)')
    ap.add_argument('--with-refs', action='store_true', help='--run also the reference arms (none, q10y, q5y, '
                    'headline, none_qr) when missing')
    ap.add_argument('--n', type=int, default=1_000_000)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--cap', type=int, default=SOLVE_DEFAULTS['cap'])
    ap.add_argument('--rounds', type=int, default=SOLVE_DEFAULTS['rounds'])
    ap.add_argument('--rollouts', type=int, default=SOLVE_DEFAULTS['rollouts'])
    ap.add_argument('--force', action='store_true', help='--solve: re-solve even if the policy files exist')
    a = ap.parse_args()
    variants = [v for v in a.variants.split(',') if v]
    if a.solve:
        solve(variants, a.workers or SOLVE_DEFAULTS['workers'], a.cap, a.rounds, a.rollouts, a.force)
    if a.check_old_seeds:
        tags = a.arms.split(',') if a.arms else [abl_tag(v) for v in variants]
        if a.run:
            run(tags, a.n, a.workers or 6, old=True)
        check_old_seeds(tags, a.n)
        return
    if a.run:
        tags = a.arms.split(',') if a.arms else [abl_tag(v) for v in variants] + [front_tag(l) for l in FRONTIER_LAMS]
        run(tags, a.n, a.workers or 6, with_refs=a.with_refs)
    if a.analyse:
        analyse(a.n)


if __name__ == '__main__':
    main()
