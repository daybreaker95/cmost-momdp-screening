"""Clinical face-validity checks of the engine against cohort evidence.

B1  Post-colonoscopy CRC after a negative first colonoscopy under the headline
    policy (c6bhi, lambda 0.001561). The policy grants a clean first
    examination an interval of 20 years in men (49 -> 69) and 15 in women
    (58 -> 73). For persons whose first colonoscopy was normal, this script
    reports CRC diagnoses by time since that examination up to the next one,
    the ratio to the no-screening arm at the same sex and ages (a
    standardised incidence ratio, the measure cohort studies report), the
    same ratio for CRC deaths occurring within the interval, CRC deaths at
    any time from those cancers, and the findings at the delayed second
    examination.

B2  Metachronous findings five years after a baseline screening colonoscopy
    at 50 or at 60, by baseline finding (normal, 1-2 early adenomas, >= 3
    early adenomas, advanced adenoma), for comparison with post-polypectomy
    surveillance cohorts. Every person is examined exactly twice (FindingRuleHook
    with a 5-year interval for every finding and age_max = baseline + 5).

Both use the per-colonoscopy log (person, year, finding) that the hooks
already write; no engine or hook code is changed. The policy arm runs on the
headline chunk seeds, so it is population-paired with results/dp/runs/none.

B2 in engines with a compressed latent-risk spread (the last two rows of the
robustness table): every person's individual_risk is raised to the power 0.75
or 0.5 and rescaled so that the pool keeps its mean. The transformation is
applied to the population that the engine draws, in the worker, so the
persons, sexes and seeds are those of the CMOST13 arms. The headline policy
is deployed unchanged in the same engines on a few chunks to check the
transformation against the published colonoscopy volume.

python -m dp.clinical_checks --run-policy --n 400000 --workers 2
python -m dp.clinical_checks --run-rules --n-rules 250000 --workers 2
python -m dp.clinical_checks --analyse --n 400000 --n-rules 250000
python -m dp.clinical_checks --run-policy-compressed --n-check 100000 --workers 2
python -m dp.clinical_checks --run-rules-compressed --ages 60 50 --n-rules 250000 --workers 2
python -m dp.clinical_checks --analyse-compressed --n-rules 250000 --n-check 100000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .common import RES, ROOT, CMOST_PY, O_NORMAL, O_ADENOMA, O_MULTI, O_ADVAD, O_EXIT
from .engine_runner import run_arm, run_chunk, job_list, aggregate, arm_dir, load_chunk

POLICY_TAG = 'dp_death_lam0.001561_c6bhi_log'
POLICY_ARM = dict(kind='policy',
                  policy_male=os.path.join(RES, 'policies', 'c6bhi_death_lam0.001561_sex1.npz'),
                  policy_female=os.path.join(RES, 'policies', 'c6bhi_death_lam0.001561_sex2.npz'),
                  observed_class=False)
RULE_ARMS = {
    'rule_50_then_55': dict(kind='rule', start=50, intervals=(5, 5, 5, 5), age_max=55),
    'rule_60_then_65': dict(kind='rule', start=60, intervals=(5, 5, 5, 5), age_max=65),
}
NONE_TAG = 'none'
RISK_POWERS = (0.75, 0.5)
POLICY_CHECK_TAG = 'dp_death_lam0.001561_c6bhi'
# robustness table (manuscript Table 5A), n = 1,000,000: the unchanged headline policy in each
# engine. Read from the evaluation-seed result files (see published_values); never hard-coded.
PERTURBED_JSON = os.path.join(RES, 'eval_perturbed_n1000000.json')
HEADLINE_TAG = 'dp_death_lam0.001561_q10y'     # the same policy in the unperturbed engine


def published_values():
    """{risk power: dict(colos, crc_deaths, noscreen_crc_deaths)} for the display
    columns. Powers 0.75 / 0.5 come from dp.perturbed_engines --analyse
    (results/dp/eval_perturbed_n1000000.json, engines 'rp0.75' / 'rp0.5'); power 1
    (CMOST13 reference row) from the 1,000,000-person headline and no-screening
    arms on the default evaluation seeds. Missing sources are omitted."""
    out = {}
    if os.path.exists(PERTURBED_JSON):
        eng = json.load(open(PERTURBED_JSON)).get('engines', {})
        for power in RISK_POWERS:
            e = eng.get(f'rp{power:g}')
            if not e:
                continue
            a = e['arms']
            out[power] = dict(colos=a[HEADLINE_TAG]['colos_per_person'], crc_deaths=a[HEADLINE_TAG]['crc_death_per_100k'],
                              noscreen_crc_deaths=a['none']['crc_death_per_100k'], source=PERTURBED_JSON)
    ph = [j['out_path'] for j in job_list({}, HEADLINE_TAG, 1_000_000, 50_000)]
    pn = [j['out_path'] for j in job_list({}, NONE_TAG, 1_000_000, 50_000)]
    if all(os.path.exists(p) for p in ph + pn):
        ah, an = aggregate(ph), aggregate(pn)
        out[1.0] = dict(colos=ah['colos_per_person'], crc_deaths=ah['crc_death_per_100k'],
                        noscreen_crc_deaths=an['crc_death_per_100k'], source='runs/' + HEADLINE_TAG + ' + runs/none (n = 1,000,000)')
    return out
FINDINGS = [(O_NORMAL, 'normal'), (O_ADENOMA, '1-2 early adenomas'), (O_MULTI, '>=3 early adenomas'),
            (O_ADVAD, 'advanced adenoma')]
OBS_LAB = {O_NORMAL: 'normal', O_ADENOMA: '1-2 early adenomas', O_MULTI: '>=3 early adenomas',
           O_ADVAD: 'advanced adenoma', O_EXIT: 'cancer or complication death'}
SEX = {1: 'men', 2: 'women'}
T_MAX = 30
BIG = 10**6


def chunk_paths(tag, n_total):
    """Existing chunk files of an arm on the default evaluation seeds, in
    dp.engine_runner.job_list order (deterministic; no directory glob)."""
    return [j['out_path'] for j in job_list({}, tag, n_total, 50_000) if os.path.exists(j['out_path'])]


# ---------------------------------------------------------------------------
# Engines with a compressed latent-risk spread
# ---------------------------------------------------------------------------
def rp_tag(tag, power):
    return f'{tag}_rp{power:g}'


def compress_risk(risk, power, pool):
    """individual_risk ** power, rescaled so that the pool keeps its mean."""
    pool = np.asarray(pool, float)
    return np.asarray(risk, float) ** power * (pool.mean() / (pool ** power).mean())


def run_chunk_compressed(job):
    """Worker entry point: engine_runner.run_chunk with the drawn population's
    individual_risk compressed (job['arm']['risk_power']). Only the function
    that prepares the population is wrapped; the engine is untouched."""
    for pth in (ROOT, CMOST_PY):
        if pth not in sys.path:
            sys.path.insert(0, pth)
    import engine_params as EP
    power = float(job['arm']['risk_power'])
    orig = EP.prepare_simulation_params
    pool = np.asarray(EP.load_cmost13()['IndividualRisk'], float)

    def prepare(n):
        p = orig(n)
        p['individual_risk'] = compress_risk(p['individual_risk'], power, pool)
        return p

    EP.prepare_simulation_params = prepare
    try:
        return run_chunk(job)
    finally:
        EP.prepare_simulation_params = orig


def run_arms_compressed(specs, workers):
    """specs: list of (arm, tag, power, n_total). All chunks share one pool."""
    jobs = []
    for arm, tag, power, n_total in specs:
        jobs += job_list(dict(arm, risk_power=float(power)), rp_tag(tag, power), n_total, 50_000)
    todo = [j for j in jobs if not os.path.exists(j['out_path'])]
    print(f'[compressed] {len(jobs) - len(todo)} cached, {len(todo)} to run, workers={workers}', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_chunk_compressed, j): j for j in todo}
        for i, f in enumerate(as_completed(futs)):
            f.result()
            print(f'  [{i + 1}/{len(todo)}] {os.path.relpath(futs[f]["out_path"], arm_dir(""))} ({time.time() - t0:.0f}s)', flush=True)
    return [j['out_path'] for j in jobs]


def exams(d):
    """Year and finding of each person's first and second logged colonoscopy
    (0 / -1 where there is none)."""
    z, y, o = (d[k].astype(np.int64) for k in ('log_z', 'log_y', 'log_obs'))
    order = np.lexsort((y, z))
    z, y, o = z[order], y[order], o[order]
    pos = np.arange(len(z))
    first = np.r_[True, z[1:] != z[:-1]] if len(z) else np.zeros(0, bool)
    rank = pos - np.maximum.accumulate(np.where(first, pos, 0))
    n = len(d['sex'])
    y0 = np.zeros(n, np.int64); o0 = np.full(n, -1, np.int64)
    y1 = np.zeros(n, np.int64); o1 = np.full(n, -1, np.int64)
    m = rank == 0; y0[z[m]] = y[m]; o0[z[m]] = o[m]
    m = rank == 1; y1[z[m]] = y[m]; o1[z[m]] = o[m]
    return y0, o0, y1, o1


def at_risk_table(start, last, dx_year, has_dx, t_max=T_MAX):
    """Person-years and diagnoses by whole years since `start`, for persons at
    risk from `start` through year `last` (inclusive)."""
    L = np.clip(last - start, -1, t_max)
    py = np.zeros(t_max + 1)
    cnt = np.bincount(L[L >= 0], minlength=t_max + 1)
    py[:] = cnt[::-1].cumsum()[::-1]                      # persons with L >= t
    t_dx = dx_year - start
    ev_mask = has_dx & (t_dx >= 0) & (t_dx <= L)
    ev = np.bincount(t_dx[ev_mask], minlength=t_max + 1).astype(float)[:t_max + 1]
    return py, ev, ev_mask


def ratio_ci(O, E, O0):
    """Observed/expected with a log-normal 95% interval that carries the Poisson
    error of both the observed count and the comparator's count; with no
    observed event the upper limit is the exact Poisson one."""
    if E <= 0:
        return float('nan'), float('nan'), float('nan')
    if O == 0:
        return 0.0, 0.0, 3.689 / E
    se_log = float(np.sqrt(1 / O + 1 / max(O0, 1)))
    r = O / E
    return float(r), float(r * np.exp(-1.96 * se_log)), float(r * np.exp(1.96 * se_log))


# ---------------------------------------------------------------------------
# B1
# ---------------------------------------------------------------------------
def analyse_b1(n_total):
    pol = chunk_paths(POLICY_TAG, n_total)
    non = chunk_paths(NONE_TAG, n_total)
    assert len(pol) == len(non) == n_total // 50_000, (len(pol), len(non))
    res = dict(n=n_total, n_chunks=len(pol))
    tot = dict(n=0, colos=0, crc_death=0, dx=0, decisions=0, fallback=0, impossible=0)
    acc = {s: dict(n_sex=0, n_first=0, first_age={}, n_neg=0, second_age={}, py=np.zeros(T_MAX + 1), ev=np.zeros(T_MAX + 1),
                   deaths_interval=0, obs1={k: 0 for k in OBS_LAB}, cancer_at_second=0, n_second=0,
                   py0=np.zeros(T_MAX + 1), ev0=np.zeros(T_MAX + 1), n0=0,
                   pym=np.zeros(T_MAX + 1), evm=np.zeros(T_MAX + 1), pym0=np.zeros(T_MAX + 1), evm0=np.zeros(T_MAX + 1),
                   first_obs={k: 0 for k in OBS_LAB}) for s in SEX}
    for pp, pn in zip(pol, non):
        d, d0 = load_chunk(pp), load_chunk(pn)
        assert d['summary']['seed'] == d0['summary']['seed']
        sex = d['sex'].astype(int)
        assert np.array_equal(sex, d0['sex'].astype(int)) and np.array_equal(d['risk'], d0['risk'])
        dy = d['death_year'].astype(np.int64)
        dx = d['diagnosed'].astype(bool); dxy = d['dx_year'].astype(np.int64)
        death = d['crc_death'].astype(bool) & (dy >= 40)
        tot['n'] += len(sex); tot['colos'] += int(d['n_policy_colo'].sum()); tot['crc_death'] += int(death.sum())
        tot['dx'] += int(dx.sum())
        hc = d['summary'].get('hook_counters', {})
        tot['decisions'] += hc.get('n_decisions', 0); tot['fallback'] += hc.get('n_fallback_wait', 0)
        tot['impossible'] += hc.get('n_impossible', 0)
        y0, o0, y1, o1 = exams(d)
        dy0 = d0['death_year'].astype(np.int64)
        dx0 = d0['diagnosed'].astype(bool); dxy0 = d0['dx_year'].astype(np.int64)
        for s in SEX:
            a = acc[s]
            ms = sex == s
            a['n_sex'] += int(ms.sum())
            had = ms & (y0 > 0)
            a['n_first'] += int(had.sum())
            for v, c in zip(*np.unique(y0[had], return_counts=True)):
                a['first_age'][int(v)] = a['first_age'].get(int(v), 0) + int(c)
            for k in OBS_LAB:
                a['first_obs'][k] += int((had & (o0 == k)).sum())
            neg = had & (o0 == O_NORMAL)
            a['n_neg'] += int(neg.sum())
            start = y0[neg]
            y_end = np.where(y1[neg] > 0, y1[neg], BIG)            # year of the next examination
            last = np.minimum(np.minimum(dy[neg], np.where(dx[neg], dxy[neg], BIG)), y_end - 1)
            py, ev, evm = at_risk_table(start, last, dxy[neg], dx[neg])
            a['py'] += py; a['ev'] += ev
            a['deaths_interval'] += int((death[neg] & evm).sum())
            # CRC deaths occurring before the next examination (alive time, not censored at diagnosis)
            pym, evd, _ = at_risk_table(start, np.minimum(dy[neg], y_end - 1), dy[neg], death[neg])
            a['pym'] += pym; a['evm'] += evd
            sec = neg & (y1 > 0)
            a['n_second'] += int(sec.sum())
            for v, c in zip(*np.unique(y1[sec], return_counts=True)):
                a['second_age'][int(v)] = a['second_age'].get(int(v), 0) + int(c)
            for k in OBS_LAB:
                a['obs1'][k] += int((sec & (o1 == k)).sum())
            a['cancer_at_second'] += int((sec & (o1 == O_EXIT) & dx & (dxy == y1)).sum())
            # no-screening comparator: same sex, alive and undiagnosed at the index age
            a0 = int(np.bincount(start).argmax()) if len(start) else 0
            a['index_age'] = a0
            m0 = (d0['sex'].astype(int) == s) & (dy0 >= a0) & (~dx0 | (dxy0 >= a0))
            a['n0'] += int(m0.sum())
            last0 = np.minimum(dy0[m0], np.where(dx0[m0], dxy0[m0], BIG))
            py0, ev0, _ = at_risk_table(np.full(int(m0.sum()), a0), last0, dxy0[m0], dx0[m0])
            a['py0'] += py0; a['ev0'] += ev0
            death0 = d0['crc_death'].astype(bool) & (dy0 >= 40)
            pym0, evd0, _ = at_risk_table(np.full(int(m0.sum()), a0), dy0[m0], dy0[m0], death0[m0])
            a['pym0'] += pym0; a['evm0'] += evd0
    res['arm'] = dict(n=tot['n'], colos_per_person=tot['colos'] / tot['n'], crc_deaths_per_100k=tot['crc_death'] / tot['n'] * 1e5,
                      crc_dx_per_100k=tot['dx'] / tot['n'] * 1e5, decisions=tot['decisions'],
                      fallback_wait=tot['fallback'], impossible_obs=tot['impossible'])
    res['by_sex'] = {}
    for s, lab in SEX.items():
        a = acc[s]
        n_neg = a['n_neg']
        gap = max(a['second_age'], key=a['second_age'].get) - a['index_age'] if a['second_age'] else T_MAX
        rate0 = np.divide(a['ev0'], a['py0'], out=np.zeros(T_MAX + 1), where=a['py0'] > 0)
        ratem0 = np.divide(a['evm0'], a['pym0'], out=np.zeros(T_MAX + 1), where=a['pym0'] > 0)
        bins = [(lo, min(lo + 5, gap)) for lo in range(0, gap, 5)]
        rows = []
        for lo, hi in bins:
            O = a['ev'][lo:hi].sum(); PY = a['py'][lo:hi].sum()
            E = float((a['py'][lo:hi] * rate0[lo:hi]).sum()); O0 = a['ev0'][lo:hi].sum(); PY0 = a['py0'][lo:hi].sum()
            sir, sir_lo, sir_hi = ratio_ci(O, E, O0)
            D = a['evm'][lo:hi].sum(); ED = float((a['pym'][lo:hi] * ratem0[lo:hi]).sum()); D0 = a['evm0'][lo:hi].sum()
            smr, smr_lo, smr_hi = ratio_ci(D, ED, D0)
            rows.append(dict(years=f'{lo}-{hi}', dx=int(O), person_years=float(PY), rate_per_100k_py=O / PY * 1e5,
                             noscreen_rate_per_100k_py=O0 / PY0 * 1e5, expected=E, sir=sir,
                             sir_lo=sir_lo, sir_hi=sir_hi,
                             crc_deaths=int(D), expected_crc_deaths=ED, smr=smr, smr_lo=smr_lo, smr_hi=smr_hi,
                             cum_dx_per_100k=a['ev'][:hi].sum() / n_neg * 1e5,
                             cum_dx_se=float(np.sqrt(a['ev'][:hi].sum())) / n_neg * 1e5,
                             noscreen_cum_dx_per_100k=a['ev0'][:hi].sum() / a['n0'] * 1e5))
        O = a['ev'][:gap].sum(); E = float((a['py'][:gap] * rate0[:gap]).sum()); O0 = a['ev0'][:gap].sum()
        sir, sir_lo, sir_hi = ratio_ci(O, E, O0)
        D = a['evm'][:gap].sum(); ED = float((a['pym'][:gap] * ratem0[:gap]).sum()); D0 = a['evm0'][:gap].sum()
        smr, smr_lo, smr_hi = ratio_ci(D, ED, D0)
        obs1 = {OBS_LAB[k]: v for k, v in a['obs1'].items()}
        res['by_sex'][lab] = dict(
            n_sex=a['n_sex'], n_first_colonoscopy=a['n_first'], first_age=a['first_age'],
            first_finding={OBS_LAB[k]: v for k, v in a['first_obs'].items()},
            n_negative_first=n_neg, index_age=a['index_age'], second_age=a['second_age'], interval_years=gap,
            intervals=rows, total=dict(dx=int(O), expected=E, sir=sir, sir_lo=sir_lo, sir_hi=sir_hi,
                                       person_years=float(a['py'][:gap].sum()),
                                       crc_deaths_in_interval=int(D), expected_crc_deaths=ED, smr=smr, smr_lo=smr_lo,
                                       smr_hi=smr_hi, cum_crc_deaths_per_100k=D / n_neg * 1e5,
                                       noscreen_cum_dx_per_100k=a['ev0'][:gap].sum() / a['n0'] * 1e5,
                                       noscreen_cum_crc_deaths_per_100k=a['evm0'][:gap].sum() / a['n0'] * 1e5,
                                       cum_dx_per_100k=O / n_neg * 1e5,
                                       crc_deaths_from_interval_cancers_per_100k=a['deaths_interval'] / n_neg * 1e5,
                                       crc_deaths_from_interval_cancers=a['deaths_interval']),
            second_exam=dict(n=a['n_second'], findings=obs1, cancer_detected=a['cancer_at_second'],
                             cancer_per_100k_examined=a['cancer_at_second'] / max(a['n_second'], 1) * 1e5,
                             advanced_adenoma_pct=100 * a['obs1'][O_ADVAD] / max(a['n_second'], 1),
                             any_adenoma_pct=100 * (a['obs1'][O_ADENOMA] + a['obs1'][O_MULTI] + a['obs1'][O_ADVAD]) / max(a['n_second'], 1)))
    return res


# ---------------------------------------------------------------------------
# B2
# ---------------------------------------------------------------------------
def analyse_b2(n_rules, arms=None):
    out = {}
    for tag, arm in (arms or RULE_ARMS).items():
        paths = chunk_paths(tag, n_rules)
        if not paths:
            continue
        A, B = arm['start'], arm['start'] + arm['intervals'][0]
        C = {s: {k: dict(n=0, interval_crc=0, second=0, obs1={j: 0 for j in OBS_LAB}, cancer_at_second=0, died_before=0)
                 for k, _ in FINDINGS} for s in SEX}
        base = {s: dict(examined=0, **{lab: 0 for _, lab in FINDINGS}, cancer_or_complication=0) for s in SEX}
        n_tot = 0
        for p in paths:
            d = load_chunk(p)
            sex = d['sex'].astype(int); n_tot += len(sex)
            dx = d['diagnosed'].astype(bool); dxy = d['dx_year'].astype(np.int64)
            y0, o0, y1, o1 = exams(d)
            assert set(np.unique(y0[y0 > 0])) <= {A} and set(np.unique(y1[y1 > 0])) <= {B}
            for s in SEX:
                ms = (sex == s) & (y0 == A)
                base[s]['examined'] += int(ms.sum())
                base[s]['cancer_or_complication'] += int((ms & (o0 == O_EXIT)).sum())
                for k, lab in FINDINGS:
                    m = ms & (o0 == k)
                    base[s][lab] += int(m.sum())
                    c = C[s][k]
                    c['n'] += int(m.sum())
                    icrc = m & dx & (dxy >= A) & (y1 == 0)        # diagnosed before the follow-up examination
                    c['interval_crc'] += int(icrc.sum())
                    sec = m & (y1 == B)
                    c['second'] += int(sec.sum())
                    c['died_before'] += int((m & ~sec & ~icrc).sum())
                    for j in OBS_LAB:
                        c['obs1'][j] += int((sec & (o1 == j)).sum())
                    c['cancer_at_second'] += int((sec & (o1 == O_EXIT) & dx & (dxy == B)).sum())
        rows = {}
        for s_lab, ss in (('men', (1,)), ('women', (2,)), ('both', (1, 2))):
            ex = sum(base[s]['examined'] for s in ss)
            r = dict(examined=ex, baseline_prevalence_pct={lab: 100 * sum(base[s][lab] for s in ss) / ex for _, lab in FINDINGS},
                     baseline_cancer_or_complication_pct=100 * sum(base[s]['cancer_or_complication'] for s in ss) / ex, findings={})
            ref = None
            for k, lab in FINDINGS:
                n = sum(C[s][k]['n'] for s in ss)
                icrc = sum(C[s][k]['interval_crc'] for s in ss)
                sec = sum(C[s][k]['second'] for s in ss)
                adv = sum(C[s][k]['obs1'][O_ADVAD] for s in ss)
                can = sum(C[s][k]['cancer_at_second'] for s in ss)
                anyad = adv + sum(C[s][k]['obs1'][O_ADENOMA] + C[s][k]['obs1'][O_MULTI] for s in ss)
                den = sec + icrc
                an = adv + can + icrc
                p = an / den if den else float('nan')
                se = float(np.sqrt(p * (1 - p) / den)) if den else float('nan')
                if ref is None:
                    ref = (p, an, den)
                rr = p / ref[0] if ref[0] > 0 else float('nan')
                se_log = float(np.sqrt(max(1 / max(an, 1) - 1 / den, 0) + max(1 / max(ref[1], 1) - 1 / ref[2], 0)))
                if lab == FINDINGS[0][1]:
                    se_log = 0.0
                r['findings'][lab] = dict(n_baseline=n, n_followed=den, interval_crc=icrc, cancer_at_followup=can,
                                          advanced_adenoma_at_followup=adv, advanced_neoplasia_pct=100 * p,
                                          advanced_neoplasia_se_pct=100 * se, rr_vs_normal=rr,
                                          rr_lo=rr * np.exp(-1.96 * se_log), rr_hi=rr * np.exp(1.96 * se_log),
                                          any_adenoma_at_followup_pct=100 * anyad / sec if sec else float('nan'),
                                          crc_pct=100 * (can + icrc) / den if den else float('nan'))
            rows[s_lab] = r
        out[tag] = dict(n=n_tot, baseline_age=A, followup_age=B, by_sex=rows)
    return out


def analyse_compressed(n_rules, n_check):
    """B2 in the engines with a compressed risk spread, and the check of the
    transformation: the unchanged headline policy's colonoscopy volume."""
    import engine_params as EP
    pool = np.asarray(EP.load_cmost13()['IndividualRisk'], float)
    res = dict(n_rules=n_rules, n_check=n_check, pool=dict(n=len(pool), mean=float(pool.mean())), engines={})
    published = published_values()
    for power in (1.0,) + RISK_POWERS:
        r = compress_risk(pool, power, pool)
        e = dict(risk_power=power, pool_cv=float(r.std() / r.mean()),
                 top5pct_share_of_risk=float(np.sort(r)[-len(r) // 20:].sum() / r.sum()), published=published.get(power))
        if power == 1.0:
            pol, rules = chunk_paths(POLICY_TAG, n_check), RULE_ARMS
        else:
            pol = chunk_paths(rp_tag(POLICY_CHECK_TAG, power), n_check)
            rules = {rp_tag(tag, power): arm for tag, arm in RULE_ARMS.items()}
            # the transformation reached the engine: stored risk = f(CMOST13 risk) person by person
            for tag in RULE_ARMS:
                for pc, p1 in zip(chunk_paths(rp_tag(tag, power), n_rules), chunk_paths(tag, n_rules)):
                    dc, d1 = load_chunk(pc), load_chunk(p1)
                    assert dc['summary']['seed'] == d1['summary']['seed'] and np.array_equal(dc['sex'], d1['sex'])
                    assert dc['summary']['arm']['risk_power'] == power
                    assert np.allclose(dc['risk'], compress_risk(d1['risk'].astype(float), power, pool), rtol=1e-4)
        if pol:
            a = aggregate(pol)
            e['policy_check'] = dict(n=a['n'], colos_per_person=a['colos_per_person'], colos_se=a['colos_se'],
                                     crc_deaths_per_100k=a['crc_death_per_100k'], crc_deaths_se=a['crc_death_se'],
                                     crc_dx_per_100k=a['incidence_per_100k'])
        e['b2'] = analyse_b2(n_rules, rules)
        res['engines'][f'{power:g}'] = e
    return res


def compressed_markdown(res):
    pub = any(e.get('published') for e in res['engines'].values())   # display columns only if a source exists
    L = ['# B2 in engines with a compressed latent-risk spread', '',
         f"individual_risk ** power, rescaled to the pool mean ({res['pool']['mean']:.3f}); power 1 is CMOST13.", '',
         '## Check of the transformation: unchanged headline policy', '',
         '| risk power | pool CV | share of risk in the top 5% | n | colonoscopies/person (chunk SE) | '
         + ('robustness table (n = 1,000,000) | ' if pub else '') + 'CRC deaths/100k (chunk SE) |'
         + (' robustness table |' if pub else ''),
         '|---|---|---|---|---|---|' + ('---|---|' if pub else '')]
    for k, e in res['engines'].items():
        c = e.get('policy_check')
        if c:
            p = e.get('published')
            pc = (f"{p['colos']:.3f} | " if p else '-- | ') if pub else ''
            pd = (f" {p['crc_deaths']:.0f} |" if p else ' -- |') if pub else ''
            L.append(f"| {k} | {e['pool_cv']:.2f} | {100 * e['top5pct_share_of_risk']:.0f}% | {c['n']:,} | {c['colos_per_person']:.3f} ({c['colos_se']:.3f}) | "
                     f"{pc}{c['crc_deaths_per_100k']:.0f} ({c['crc_deaths_se']:.0f}) |{pd}")
    L += ['', '## Advanced neoplasia within five years by baseline finding', '',
          '| examinations | risk power | sex | adenoma at baseline % | normal: risk % | 1-2 early adenomas: risk %, RR (95% CI) | >=3 early adenomas: risk %, RR (95% CI) | advanced adenoma: risk %, RR (95% CI) |',
          '|---|---|---|---|---|---|---|---|']
    for age in (60, 50):
        for k, e in res['engines'].items():
            for tag, b in e['b2'].items():
                if b['baseline_age'] != age:
                    continue
                for s_lab, r in b['by_sex'].items():
                    f = r['findings']
                    cell = lambda x: f"{x['advanced_neoplasia_pct']:.2f}, {x['rr_vs_normal']:.2f} ({x['rr_lo']:.2f}-{x['rr_hi']:.2f})"
                    L.append(f"| {b['baseline_age']} and {b['followup_age']} (n = {b['n']:,}) | {k} | {s_lab} | "
                             f"{100 - r['baseline_prevalence_pct']['normal'] - r['baseline_cancer_or_complication_pct']:.1f} | "
                             f"{f['normal']['advanced_neoplasia_pct']:.2f} | {cell(f['1-2 early adenomas'])} | "
                             f"{cell(f['>=3 early adenomas'])} | {cell(f['advanced adenoma'])} |")
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------------------
def to_markdown(res):
    L = ['# Clinical face-validity checks of the engine', '']
    b1 = res.get('b1')
    if b1:
        a = b1['arm']
        L += [f"## B1. Post-colonoscopy CRC after a negative first colonoscopy (headline policy, n = {b1['n']:,})", '',
              f"Arm check: {a['colos_per_person']:.3f} colonoscopies/person, {a['crc_deaths_per_100k']:.1f} CRC deaths/100k, "
              f"{a['crc_dx_per_100k']:.1f} CRC diagnoses/100k; {a['decisions']:,} decisions, "
              f"{a['fallback_wait']} fallback WAIT, {a['impossible_obs']} impossible observations.", '']
        for lab, s in b1['by_sex'].items():
            t = s['total']; e = s['second_exam']
            L += [f"### {lab.capitalize()}: first colonoscopy at {s['index_age']}, next at {s['index_age'] + s['interval_years']}", '',
                  f"{s['n_negative_first']:,} of {s['n_first_colonoscopy']:,} first colonoscopies were normal "
                  f"({100 * s['n_negative_first'] / s['n_first_colonoscopy']:.1f}%). First ages {s['first_age']}; second ages {s['second_age']}.", '',
                  '| years since negative colonoscopy | person-years | CRC dx | rate /100k PY | no-screening rate /100k PY | incidence ratio (95% CI) | CRC deaths | mortality ratio (95% CI) | cumulative dx /100k (SE) | no-screening cumulative dx /100k |',
                  '|---|---|---|---|---|---|---|---|---|---|']
            for r in s['intervals']:
                L.append(f"| {r['years']} | {r['person_years']:,.0f} | {r['dx']} | {r['rate_per_100k_py']:.1f} | {r['noscreen_rate_per_100k_py']:.1f} | "
                         f"{r['sir']:.2f} ({r['sir_lo']:.2f}-{r['sir_hi']:.2f}) | {r['crc_deaths']} | "
                         f"{r['smr']:.2f} ({r['smr_lo']:.2f}-{r['smr_hi']:.2f}) | {r['cum_dx_per_100k']:.0f} ({r['cum_dx_se']:.0f}) | "
                         f"{r['noscreen_cum_dx_per_100k']:.0f} |")
            L += ['', f"Whole interval: {t['dx']} diagnoses ({t['cum_dx_per_100k']:.0f} per 100k), ratio to no screening "
                      f"{t['sir']:.2f} ({t['sir_lo']:.2f}-{t['sir_hi']:.2f}) [no screening: {t['noscreen_cum_dx_per_100k']:.0f} per 100k]; "
                      f"CRC deaths within the interval {t['crc_deaths_in_interval']} ({t['cum_crc_deaths_per_100k']:.0f} per 100k), ratio "
                      f"{t['smr']:.2f} ({t['smr_lo']:.2f}-{t['smr_hi']:.2f}) [no screening: {t['noscreen_cum_crc_deaths_per_100k']:.0f} per 100k]; "
                      f"CRC deaths at any time from these cancers "
                      f"{t['crc_deaths_from_interval_cancers_per_100k']:.0f} per 100k ({t['crc_deaths_from_interval_cancers']}).", '',
                  f"Second examination (n = {e['n']:,}): cancer {e['cancer_per_100k_examined']:.0f} per 100k examined ({e['cancer_detected']}), "
                  f"advanced adenoma {e['advanced_adenoma_pct']:.2f}%, any adenoma {e['any_adenoma_pct']:.1f}%. Findings: {e['findings']}", '']
    for tag, b in (res.get('b2') or {}).items():
        L += [f"## B2. Findings at {b['followup_age']} after a baseline colonoscopy at {b['baseline_age']} ({tag}, n = {b['n']:,})", '']
        for s_lab, r in b['by_sex'].items():
            L += [f"### {s_lab} (examined at baseline: {r['examined']:,})", '',
                  '| baseline finding | baseline prevalence % | followed | advanced neoplasia % (SE) | RR vs normal (95% CI) | advanced adenoma | cancer at follow-up | interval CRC | CRC % | any adenoma at follow-up % |',
                  '|---|---|---|---|---|---|---|---|---|---|']
            for lab, f in r['findings'].items():
                L.append(f"| {lab} | {r['baseline_prevalence_pct'][lab]:.1f} | {f['n_followed']:,} | {f['advanced_neoplasia_pct']:.2f} ({f['advanced_neoplasia_se_pct']:.2f}) | "
                         f"{'1 (reference)' if lab == FINDINGS[0][1] else '%.2f (%.2f-%.2f)' % (f['rr_vs_normal'], f['rr_lo'], f['rr_hi'])} | "
                         f"{f['advanced_adenoma_at_followup']} | {f['cancer_at_followup']} | "
                         f"{f['interval_crc']} | {f['crc_pct']:.2f} | {f['any_adenoma_at_followup_pct']:.1f} |")
            L.append('')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-policy', action='store_true')
    ap.add_argument('--run-rules', action='store_true')
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--n', type=int, default=400_000)
    ap.add_argument('--n-rules', type=int, default=250_000)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--run-policy-compressed', action='store_true')
    ap.add_argument('--run-rules-compressed', action='store_true')
    ap.add_argument('--analyse-compressed', action='store_true')
    ap.add_argument('--n-check', type=int, default=100_000)
    ap.add_argument('--ages', type=int, nargs='+', default=[60, 50])
    ap.add_argument('--powers', type=float, nargs='+', default=list(RISK_POWERS))
    a = ap.parse_args()
    if a.run_policy_compressed:
        run_arms_compressed([(POLICY_ARM, POLICY_CHECK_TAG, pw, a.n_check) for pw in a.powers], a.workers)
    if a.run_rules_compressed:
        specs = [(arm, tag, pw, a.n_rules) for age in a.ages for tag, arm in RULE_ARMS.items() if arm['start'] == age
                 for pw in a.powers]
        run_arms_compressed(specs, a.workers)
    if a.analyse_compressed:
        for pth in (ROOT, CMOST_PY):
            if pth not in sys.path:
                sys.path.insert(0, pth)
        res = analyse_compressed(a.n_rules, a.n_check)
        out = os.path.join(RES, f'clinical_checks_compressed_n{a.n_rules}.json')
        with open(out, 'w') as f:
            json.dump(res, f, indent=1, default=float)
        md = compressed_markdown(res)
        with open(out.replace('.json', '.md'), 'w', encoding='utf-8') as f:
            f.write(md)
        print(md)
        print('saved', out)
    if a.run_policy:
        run_arm(POLICY_ARM, POLICY_TAG, a.n, chunk=50_000, workers=a.workers)
    if a.run_rules:
        for tag, arm in RULE_ARMS.items():
            print(f'== arm {tag}: {arm}', flush=True)
            run_arm(arm, tag, a.n_rules, chunk=50_000, workers=a.workers)
    if a.analyse:
        res = {}
        if len(chunk_paths(POLICY_TAG, a.n)) == a.n // 50_000:
            res['b1'] = analyse_b1(a.n)
        res['b2'] = analyse_b2(a.n_rules)
        out = os.path.join(RES, f'clinical_checks_n{a.n}.json')
        with open(out, 'w') as f:
            json.dump(res, f, indent=1, default=float)
        md = to_markdown(res)
        with open(out.replace('.json', '.md'), 'w', encoding='utf-8') as f:
            f.write(md)
        print(md)
        print('saved', out)


if __name__ == '__main__':
    main()
