"""Attendance that depends on latent risk (missing not at random):
Supplementary Table S19 and the Section 6.7 paragraph "When attendance
instead depended on latent risk ...".

Scenarios (every due colonoscopy is attended with a per-person probability):
  mcar072 : everyone 0.72 (MCAR; the population mean of mnar04)
  mnar04  : top 20 % of CMOST's individual risk multiplier 0.4, the rest 0.8
  mnar02  : top 20 % 0.2, the rest 0.8 (strong MNAR)
"Top 20 %" = individual_risk above the 0.8 quantile of CMOST13's
individual-risk source pool (dp.common.risk_thresholds(load_settings_pool(),
(0.8,)) = 3.6182, the same cut as the second class boundary of the c6b
kernels). The engine draws each person's risk from that pool, so the expected
share is exactly 20 % (about 19.8 % in a given chunk).

Arms per scenario (policies unchanged; a no-show yields no colonoscopy and no
observation, the adaptive policy re-plans at the next annual decision):
  q10y_lost                    fixed 50/60/70, a missed slot is lost
  q10y_recall                  fixed 50/60/70, re-invited every year until attended
  bestfixed_54_64_74_recall    best fixed 54/64/74, annual recall
  dp_lam0.001561               headline adaptive policy (policies/c6bhi_death_lam0.001561)
  dp_lam0.001189               adaptive policy at lambda 0.001189 (policies/c6bhi2_death_lam0.001189)
Full attendance on the same persons ("Under full attendance on the same
400,000 persons" line): the standard 1,000,000-person evaluation arms
'dp_death_lam0.001561_q10y', 'q10y', 'bestfixed_q10y_54_64_74' (their first
8 chunks are these 400,000 persons; they are produced by the main queue and
are NOT run here unless --with-standard is given), plus one extra arm
attendance_mnar/full/dp_lam0.001189 (run here; not in the table).

Implementation. The attendance draw is the one of the stock hooks
(dp/hooks.py: a hook-local rng seeded seed + 4242, one uniform per due
invitation, no-show iff u >= p), with p taken per person. All arms swap in the
subclasses below (for MCAR p = 0.72 for everyone, which reproduces the stock
hooks with adherence = 0.72 bit for bit) through a wrapper worker that patches
engine_runner.build_hook (the same construction as
dp.perturbed_engines.run_chunk_perturbed). With the same seed the MCAR and MNAR
arms of one programme share the uniform stream until the attendance decisions
diverge.

Statistics: colonoscopies per person (n_policy_colo), CRC deaths per 100,000
(ages >= 40), diagnoses per 100,000, life-years per 1000 from age 40, overall
and in the top-20 % stratum; contrasts are chunk-paired (8 chunk pairs, ddof 1,
t(7) interval), with the person-level SE alongside.

--check-old-seeds runs arms on the seeds of the estimation cohorts
(results/dp/runs/oldseed_check/attendance_mnar/...) for one purpose only: to
see whether this implementation reproduces the values first reported in S19
(run with other code, on those seeds). Nothing from there enters a result.

python -m dp.attendance_mnar --run --n 400000 --workers 6
python -m dp.attendance_mnar --analyse --n 400000
python -m dp.attendance_mnar --check-old-seeds --run --n 400000 --workers 6 [--scenarios ... --arms q10y_lost]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy import stats

from .common import RES, RUNS, ROOT, CMOST_PY
from . import engine_runner as ER
from .engine_runner import (job_list, load_chunk, aggregate, efficiency, estimation_chunk_seeds, chunk_seeds,
                            assert_eval_seeds_disjoint)
from . import hooks as H

POL = os.path.join(RES, 'policies')
CHUNK = 50_000
TOP_Q = 0.8                     # top 20 % of the individual risk multiplier

SCENARIOS = {
    'mcar072': dict(label='MCAR 0.72', kind='homog', alpha=0.72),
    'mnar04': dict(label='MNAR 0.4/0.8', kind='risk_top', q=TOP_Q, p_top=0.4, p_rest=0.8),
    'mnar02': dict(label='Strong MNAR 0.2/0.8', kind='risk_top', q=TOP_Q, p_top=0.2, p_rest=0.8),
}


def _pol(prefix, lam):
    return dict(kind='policy', observed_class=False,
                policy_male=os.path.join(POL, f'{prefix}_death_lam{lam:.6g}_sex1.npz'),
                policy_female=os.path.join(POL, f'{prefix}_death_lam{lam:.6g}_sex2.npz'))


PROGRAMMES = {
    'q10y_lost': dict(kind='fixed', ages=[50, 60, 70]),
    'q10y_recall': dict(kind='fixed', ages=[50, 60, 70], recall=True),
    'bestfixed_54_64_74_recall': dict(kind='fixed', ages=[54, 64, 74], recall=True),
    'dp_lam0.001561': _pol('c6bhi', 0.001561),
    'dp_lam0.001189': _pol('c6bhi2', 0.001189),
}
LABEL = {'q10y_lost': '10-yearly, missed slot lost', 'q10y_recall': '10-yearly + annual recall',
         'bestfixed_54_64_74_recall': 'Best fixed 54/64/74 + annual recall',
         'dp_lam0.001561': 'Adaptive, lambda = 0.001561 (unchanged)',
         'dp_lam0.001189': 'Adaptive, lambda = 0.001189 (unchanged)'}
# full attendance: standard evaluation tags (produced by the main queue) + one extra arm run here
FULL_STANDARD = {'dp_lam0.001561': ('dp_death_lam0.001561_q10y', _pol('c6bhi', 0.001561)),
                 'q10y': ('q10y', dict(kind='fixed', ages=[50, 60, 70])),
                 'bestfixed_54_64_74': ('bestfixed_q10y_54_64_74', dict(kind='fixed', ages=[54, 64, 74]))}
FULL_EXTRA = {'dp_lam0.001189': ('attendance_mnar/full/dp_lam0.001189', _pol('c6bhi2', 0.001189))}
NONE_TAG = 'none'

# Table S19 contrasts (A - B); the first three are the table rows, the rest are extra
CONTRASTS = [('dp_lam0.001561', 'bestfixed_54_64_74_recall'), ('dp_lam0.001189', 'bestfixed_54_64_74_recall'),
             ('dp_lam0.001189', 'q10y_recall'),
             ('dp_lam0.001561', 'q10y_recall'), ('dp_lam0.001561', 'q10y_lost'), ('dp_lam0.001189', 'q10y_lost'),
             ('bestfixed_54_64_74_recall', 'q10y_recall'), ('dp_lam0.001189', 'dp_lam0.001561')]
FULL_CONTRASTS = [('dp_lam0.001561', 'bestfixed_54_64_74'), ('dp_lam0.001561', 'q10y'),
                  ('dp_lam0.001189', 'bestfixed_54_64_74'), ('dp_lam0.001189', 'q10y'),
                  ('dp_lam0.001189', 'dp_lam0.001561')]

# Supplementary Table S19 as first reported (estimation-seed persons, other code): (colos/person, deaths/100k)
REPORTED_OLD_SEEDS = {
    'mcar072': {'q10y_lost': (1.85, 1192), 'q10y_recall': (2.56, 1018), 'bestfixed_54_64_74_recall': (2.42, 949),
                'dp_lam0.001561': (2.14, 931), 'dp_lam0.001189': (2.69, 856)},
    'mnar04': {'q10y_lost': (1.86, 1327), 'q10y_recall': (2.56, 1013), 'bestfixed_54_64_74_recall': (2.42, 998),
               'dp_lam0.001561': (2.08, 993), 'dp_lam0.001189': (2.61, 889)},
    'mnar02': {'q10y_lost': (1.75, 1468), 'q10y_recall': (2.50, 1057), 'bestfixed_54_64_74_recall': (2.35, 1044),
               'dp_lam0.001561': (1.95, 1078), 'dp_lam0.001189': (2.45, 993)},
    'mnar02_top20': {'q10y_lost': (0.51, 4383), 'q10y_recall': (2.19, 2489), 'bestfixed_54_64_74_recall': (1.98, 2456),
                     'dp_lam0.001561': (1.77, 2597), 'dp_lam0.001189': (2.06, 2358)},
    'contrasts_death': {  # (mean, SE) per scenario: mcar072, mnar04, mnar02, mnar02 top 20 %
        'dp_lam0.001561 - bestfixed_54_64_74_recall': [(-18.2, 23.7), (-5.2, 14.8), (34.2, 14.5), (140.9, 64.8)],
        'dp_lam0.001189 - bestfixed_54_64_74_recall': [(-92.8, 13.1), (-109.5, 32.2), (-51.2, 16.1), (-97.5, 66.6)],
        'dp_lam0.001189 - q10y_recall': [(-161.2, 27.7), (-124.0, 20.7), (-64.2, 16.2), (-130.6, 42.0)]},
    'full_attendance': {'dp_lam0.001561': (2.29, 898), 'q10y': (2.58, 1023), 'bestfixed_54_64_74': (2.44, 977)},
}


# ---------------------------------------------------------------------------
# risk threshold and per-person attendance probabilities
# ---------------------------------------------------------------------------
_THR = {}


def top_threshold(q=TOP_Q):
    """The q-quantile of CMOST13's individual-risk source pool."""
    if q not in _THR:
        for pth in (ROOT, CMOST_PY):
            if pth not in sys.path:
                sys.path.insert(0, pth)
        from .common import load_settings_pool, risk_thresholds
        _THR[q] = float(risk_thresholds(load_settings_pool(), (q,))[0])
    return _THR[q]


def is_top(risk, q=TOP_Q):
    """Top-20 % indicator; side='right' as dp.common.risk_class_of. The pool
    has no value within 1e-3 of the cut, so the float32 risk stored in the
    chunk files classifies exactly as the engine's float64 risk."""
    return np.asarray(risk, float) > top_threshold(q)


def person_probs(spec, risk):
    risk = np.asarray(risk, float)
    if spec['kind'] == 'homog':
        return np.full(len(risk), float(spec['alpha']))
    if spec['kind'] == 'risk_top':
        return np.where(is_top(risk, spec['q']), float(spec['p_top']), float(spec['p_rest']))
    raise ValueError(spec)


# ---------------------------------------------------------------------------
# hooks: the stock hooks with a per-person attendance probability
# ---------------------------------------------------------------------------
class _PersonAttendance:
    """Mixin: before the stock decide_one draws attendance (`self.adherence < 1
    and rng.random() >= self.adherence`), set self.adherence to the person's
    own probability. Same rng (seed + 4242), same one-uniform-per-due-
    invitation discipline as the homogeneous scenarios."""
    p_person = None
    top = None

    def decide_one(self, z, y, s_true=None):
        self.adherence = float(self.p_person[z])
        return super().decide_one(z, y, s_true)

    def _mnar_counters(self):
        m = np.asarray(self.n_missed)
        return dict(n_missed=int(m.sum()), n_missed_top20=int(m[self.top].sum()), n_top20=int(self.top.sum()),
                    n_persons=int(len(self.top)))


class PersonAttendanceFixedHook(_PersonAttendance, H.FixedScheduleNoDxHook):
    def counters(self):
        return self._mnar_counters()


class PersonAttendancePolicyHook(_PersonAttendance, H.BeliefPolicyHook):
    def counters(self):
        c = H._counters_of_belief_hook(self)
        c.update(self._mnar_counters())
        return c


_ORIG_BUILD_HOOK = ER.build_hook


def build_hook_mnar(arm, p, seed, n):
    """engine_runner.build_hook, plus arm['attendance'] (a SCENARIOS spec):
    the stock hook is built (adherence < 1 so that its rng exists either way)
    and switched to the per-person subclass."""
    spec = arm.get('attendance')
    if spec is None:
        return _ORIG_BUILD_HOOK(arm, p, seed, n)
    base = {k: v for k, v in arm.items() if k not in ('attendance', 'scenario')}
    base['adherence'] = 0.5
    h = _ORIG_BUILD_HOOK(base, p, seed, n)
    if type(h) is H.FixedScheduleNoDxHook:
        h.__class__ = PersonAttendanceFixedHook
    elif type(h) is H.BeliefPolicyHook:
        h.__class__ = PersonAttendancePolicyHook
    else:
        raise ValueError(f'per-person attendance not supported for arm kind {arm["kind"]}')
    risk = np.asarray(p['individual_risk'], float)
    h.p_person = person_probs(spec, risk)
    h.top = is_top(risk, spec.get('q', TOP_Q))
    return h


def run_chunk_mnar(job):
    """Worker entry point: engine_runner.run_chunk with build_hook_mnar."""
    ER.build_hook = build_hook_mnar
    try:
        return ER.run_chunk(job)
    finally:
        ER.build_hook = _ORIG_BUILD_HOOK


# ---------------------------------------------------------------------------
# arms and jobs
# ---------------------------------------------------------------------------
def arm_def(scen, prog):
    spec = SCENARIOS[scen]
    a = dict(PROGRAMMES[prog])
    # MCAR too goes through the per-person subclass (p = 0.72 for everyone):
    # its draws are bit-identical to the stock hook with adherence = 0.72
    # (smoke-tested), and it records the missed-invitation counters
    a['attendance'] = {k: v for k, v in spec.items() if k != 'label'}
    return a


def tag_of(scen, prog, old=False):
    return ('oldseed_check/' if old else '') + f'attendance_mnar/{scen}/{prog}'


def _seeds(n_chunks, old):
    if old:
        return estimation_chunk_seeds(n_chunks)
    s = chunk_seeds(n_chunks)
    assert_eval_seeds_disjoint(s)
    return s


def _reroot(jobs, runs_root):
    if runs_root and os.path.abspath(runs_root) != os.path.abspath(RUNS):
        for j in jobs:
            j['out_path'] = os.path.join(runs_root, os.path.relpath(j['out_path'], RUNS))
    return jobs


def jobs_for(scens, progs, n_total, chunk=CHUNK, old=False, runs_root=None, full_extra=True, with_standard=False):
    n_chunks = int(np.ceil(n_total / chunk))
    seeds = None if not old else _seeds(n_chunks, True)    # None -> job_list's evaluation seeds (+ disjointness guard)
    jobs = []
    for scen in scens:
        for prog in progs:
            jobs += job_list(arm_def(scen, prog), tag_of(scen, prog, old), n_total, chunk, seeds=seeds)
    if not old:
        if full_extra:
            for t, arm in FULL_EXTRA.values():
                jobs += job_list(arm, t, n_total, chunk)
        if with_standard:
            for t, arm in FULL_STANDARD.values():
                jobs += job_list(arm, t, n_total, chunk)
    return _reroot(jobs, runs_root)


def run(jobs, workers):
    todo = [j for j in jobs if not os.path.exists(j['out_path'])]
    print(f'[attendance_mnar] {len(jobs) - len(todo)} cached, {len(todo)} to run, workers={workers}', flush=True)
    t0 = time.time()
    if workers <= 1:
        for i, j in enumerate(todo):
            run_chunk_mnar(j)
            print(f'  [{i + 1}/{len(todo)}] {j["out_path"]} ({time.time() - t0:.0f}s)', flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_chunk_mnar, j): j for j in todo}
        for i, f in enumerate(as_completed(futs)):
            f.result()
            print(f'  [{i + 1}/{len(todo)}] {os.path.relpath(futs[f]["out_path"], RUNS)} ({time.time() - t0:.0f}s)',
                  flush=True)


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
KEYS = ('colos', 'death', 'dx', 'ly', 'comp')


def person_vals(d):
    dy = d['death_year'].astype(int)
    return {'colos': d['n_policy_colo'].astype(float),
            'death': (d['crc_death'] & (dy >= 40)).astype(float) * 1e5,
            'comp': (d['comp_death'] & (dy >= 40)).astype(float) * 1e5,
            'dx': d['diagnosed'].astype(float) * 1e5,
            'ly': np.maximum(dy - 1 - 40, 0).astype(float) * 1e3}


class Arm:
    """Per-person outcome vectors of one arm's chunks (seed order of the job list)."""

    def __init__(self, paths):
        self.seeds, self.vals, self.top, self.counters = [], [], [], []
        for pth in paths:
            d = load_chunk(pth)
            self.seeds.append(int(d['summary']['seed']))
            self.vals.append(person_vals(d))
            self.top.append(is_top(d['risk']))
            self.risk0 = d['risk'][:50]
            self.counters.append(d['summary'].get('hook_counters', {}))

    def mask(self, i, stratum):
        return self.top[i] if stratum == 'top20' else np.ones(len(self.top[i]), bool)

    def rates(self, stratum='all'):
        out = {}
        n = sum(int(self.mask(i, stratum).sum()) for i in range(len(self.vals)))
        for k in KEYS:
            tot = sum(float(v[k][self.mask(i, stratum)].sum()) for i, v in enumerate(self.vals))
            per = np.array([v[k][self.mask(i, stratum)].mean() for i, v in enumerate(self.vals)])
            out[k] = tot / n
            out[k + '_se_chunk'] = float(per.std(ddof=1) / np.sqrt(len(per))) if len(per) > 1 else float('nan')
        out['n'] = n
        out['n_chunks'] = len(self.vals)
        return out

    def counter_totals(self):
        keys = set().union(*[set(c) for c in self.counters]) if self.counters else set()
        return {k: int(sum(c.get(k, 0) for c in self.counters)) for k in sorted(keys)}


def paired(A: Arm, B: Arm, stratum='all'):
    """Chunk-paired A - B (per-chunk stratum means; SE over chunk pairs, ddof 1,
    t interval) and the person-level SE (same persons in the same order)."""
    assert A.seeds == B.seeds, 'chunk seeds differ'
    out = {}
    for k in KEYS:
        dc, dp_ = [], []
        for i in range(len(A.vals)):
            m = A.mask(i, stratum)
            assert np.array_equal(m, B.mask(i, stratum)), 'populations differ'
            dc.append(A.vals[i][k][m].mean() - B.vals[i][k][m].mean())
            dp_.append(A.vals[i][k][m] - B.vals[i][k][m])
        dc = np.array(dc); pv = np.concatenate(dp_)
        kk = len(dc)
        se = float(dc.std(ddof=1) / np.sqrt(kk)) if kk > 1 else float('nan')
        tc = stats.t.ppf(0.975, kk - 1) if kk > 1 else float('nan')
        t = dc.mean() / se if se and se > 0 else float('inf')
        out[k] = dict(mean=float(dc.mean()), se_chunk=se, n_chunks=kk,
                      ci95_t=[float(dc.mean() - tc * se), float(dc.mean() + tc * se)],
                      p_two_sided=float(2 * stats.t.sf(abs(t), kk - 1)) if kk > 1 else float('nan'),
                      se_person=float(pv.std(ddof=1) / np.sqrt(len(pv))), n_persons=int(len(pv)))
    return out


def _paths(tag, n_total, chunk, runs_root, old=False):
    seeds = _seeds(int(np.ceil(n_total / chunk)), True) if old else None
    return [j['out_path'] for j in _reroot(job_list({'kind': 'none'}, tag, n_total, chunk, seeds=seeds), runs_root)]


def _load(tag, n_total, chunk, runs_root, old=False, required=True):
    P = _paths(tag, n_total, chunk, runs_root, old)
    miss = [p for p in P if not os.path.exists(p)]
    if miss:
        if required:
            raise SystemExit(f'missing {len(miss)} chunk(s) of {tag}, e.g. {miss[0]}')
        print(f'  [skip] {tag}: {len(miss)} of {len(P)} chunks missing')
        return None
    return Arm(P)


def analyse(n_total, chunk=CHUNK, runs_root=None, out_dir=RES, scens=tuple(SCENARIOS), progs=tuple(PROGRAMMES)):
    t0 = time.time()
    thr = top_threshold()
    out = dict(n=n_total, chunk=chunk, n_chunks=int(np.ceil(n_total / chunk)),
               seeds='evaluation (engine_runner.BASE_SEED + 1000 i, first n/chunk)',
               top20_definition=f'individual_risk > {thr:.6f} (0.8 quantile of the CMOST13 individual-risk pool)',
               scenarios={s: SCENARIOS[s] for s in scens}, programmes={p: LABEL[p] for p in progs},
               cells={}, contrasts={}, cross_scenario={}, full_attendance={}, none=None)
    arms = {s: {p: _load(tag_of(s, p), n_total, chunk, runs_root) for p in progs} for s in scens}
    ref = next(iter(arms[scens[0]].values()))
    out['chunk_seed_list'] = list(ref.seeds)
    out['top20_share'] = float(np.mean(np.concatenate(ref.top)))
    for s in scens:
        for p, A in arms[s].items():
            assert np.array_equal(A.risk0, ref.risk0), 'populations differ across arms'
        out['cells'][s] = {p: dict(label=LABEL[p], all=A.rates('all'), top20=A.rates('top20'),
                                   hook_counters=A.counter_totals())
                           for p, A in arms[s].items()}
        for p, A in arms[s].items():
            hc = out['cells'][s][p]['hook_counters']
            if 'n_missed_top20' in hc:      # realised attendance = attended / (attended + missed) due invitations
                colo_all = out['cells'][s][p]['all']['colos'] * out['cells'][s][p]['all']['n']
                colo_top = out['cells'][s][p]['top20']['colos'] * out['cells'][s][p]['top20']['n']
                hc['attendance_realised_all'] = colo_all / max(colo_all + hc['n_missed'], 1)
                hc['attendance_realised_top20'] = colo_top / max(colo_top + hc['n_missed_top20'], 1)
        out['contrasts'][s] = {}
        for a, b in CONTRASTS:
            if a in arms[s] and b in arms[s]:
                out['contrasts'][s][f'{a} - {b}'] = dict(all=paired(arms[s][a], arms[s][b], 'all'),
                                                         top20=paired(arms[s][a], arms[s][b], 'top20'))
    # same programme, scenario vs MCAR (paired: same persons)
    if 'mcar072' in scens:
        for s in scens:
            if s == 'mcar072':
                continue
            out['cross_scenario'][f'{s} - mcar072'] = {
                p: dict(all=paired(arms[s][p], arms['mcar072'][p], 'all'),
                        top20=paired(arms[s][p], arms['mcar072'][p], 'top20')) for p in progs}
    # full attendance on the same persons
    full = {}
    for k, (t, _) in list(FULL_STANDARD.items()) + list(FULL_EXTRA.items()):
        A = _load(t, n_total, chunk, runs_root, required=False)
        if A is not None:
            assert np.array_equal(A.risk0, ref.risk0)
            full[k] = A
            out['full_attendance'][k] = dict(tag=t, all=A.rates('all'), top20=A.rates('top20'))
    out['full_attendance_contrasts'] = {f'{a} - {b}': dict(all=paired(full[a], full[b], 'all'),
                                                           top20=paired(full[a], full[b], 'top20'))
                                        for a, b in FULL_CONTRASTS if a in full and b in full}
    # each attendance arm vs the same programme at full attendance
    same = {'q10y_lost': 'q10y', 'q10y_recall': 'q10y', 'bestfixed_54_64_74_recall': 'bestfixed_54_64_74',
            'dp_lam0.001561': 'dp_lam0.001561', 'dp_lam0.001189': 'dp_lam0.001189'}
    out['vs_full_attendance'] = {s: {p: dict(all=paired(arms[s][p], full[same[p]], 'all'),
                                             top20=paired(arms[s][p], full[same[p]], 'top20'))
                                     for p in progs if same[p] in full} for s in scens}
    N = _load(NONE_TAG, n_total, chunk, runs_root, required=False)
    if N is not None:
        base = aggregate(_paths(NONE_TAG, n_total, chunk, runs_root))
        out['none'] = dict(all=N.rates('all'), top20=N.rates('top20'))
        for s in scens:
            for p in progs:
                r = aggregate(_paths(tag_of(s, p), n_total, chunk, runs_root))
                out['cells'][s][p]['efficiency_vs_none'] = efficiency(r, base)
                out['cells'][s][p]['vs_none'] = dict(all=paired(arms[s][p], N, 'all'), top20=paired(arms[s][p], N, 'top20'))
    out['reported_old_seeds'] = REPORTED_OLD_SEEDS
    out['elapsed_sec'] = time.time() - t0

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'eval_attendance_mnar_n{n_total}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    md = path[:-5] + '.md'
    with open(md, 'w', encoding='utf-8') as f:
        f.write(render_md(out, scens, progs) + '\n')
    print(render_md(out, scens, progs))
    print('saved', path, md)
    return out


def render_md(out, scens, progs):
    L = [f"# Attendance that depends on latent risk (Supplementary Table S19), n = {out['n']:,} per arm", '',
         f"Evaluation seeds; {out['n_chunks']} chunk pairs. Top 20 %: {out['top20_definition']}; realised share "
         f"{100 * out['top20_share']:.2f} %. Cells: colonoscopies per person / CRC deaths per 100,000. "
         'Contrasts: chunk-paired mean +- SE per 100,000 (person-level SE in brackets).', '']
    st = 'mnar02' if 'mnar02' in scens else scens[-1]      # S19's last column: top 20 %, strong MNAR
    hdr = '| Arm | ' + ' | '.join(SCENARIOS[s]['label'] for s in scens) + ' | Top 20 % risk, ' + SCENARIOS[st]['label'] + ' |'
    L += [hdr, '|---' * (len(scens) + 2) + '|']
    for p in progs:
        c = [out['cells'][s][p]['all'] for s in scens] + [out['cells'][st][p]['top20']]
        L.append(f'| {LABEL[p]} | ' + ' | '.join(f"{x['colos']:.2f} / {x['death']:.0f}" for x in c) + ' |')
    for a, b in CONTRASTS[:3]:
        k = f'{a} - {b}'
        if k not in out['contrasts'][scens[0]]:
            continue
        c = [out['contrasts'][s][k]['all']['death'] for s in scens] + [out['contrasts'][st][k]['top20']['death']]
        L.append(f'| Delta deaths: {k} | ' + ' | '.join(f"{x['mean']:+.1f} +- {x['se_chunk']:.1f} [{x['se_person']:.1f}]"
                                                         for x in c) + ' |')
    fa = out['full_attendance']
    if fa:
        L += ['', 'Under full attendance on the same persons: ' + '; '.join(
            f"{k} {v['all']['colos']:.2f} / {v['all']['death']:.0f}" for k, v in fa.items()) + '.']
        for k, v in out['full_attendance_contrasts'].items():
            L.append(f"- full attendance, {k}: deaths {v['all']['death']['mean']:+.1f} +- {v['all']['death']['se_chunk']:.1f}, "
                     f"colos {v['all']['colos']['mean']:+.3f}")
    L += ['', '## All contrasts (deaths; colonoscopies), overall and top 20 %', '']
    for s in scens:
        for k, v in out['contrasts'][s].items():
            L.append(f"- {SCENARIOS[s]['label']}, {k}: all {v['all']['death']['mean']:+.1f} +- {v['all']['death']['se_chunk']:.1f} "
                     f"({v['all']['colos']['mean']:+.3f} colos); top 20 % {v['top20']['death']['mean']:+.1f} +- "
                     f"{v['top20']['death']['se_chunk']:.1f} ({v['top20']['colos']['mean']:+.3f} colos)")
    L += ['', '## Realised attendance (attended / due invitations)', '']
    for s in scens:
        for p in progs:
            hc = out['cells'][s][p]['hook_counters']
            if 'attendance_realised_all' in hc:
                L.append(f"- {SCENARIOS[s]['label']}, {LABEL[p]}: all {hc['attendance_realised_all']:.3f}, "
                         f"top 20 % {hc['attendance_realised_top20']:.3f}")
    return '\n'.join(L)


# ---------------------------------------------------------------------------
def check_old_seeds(n_total, scens, progs, chunk=CHUNK, runs_root=None):
    """Compare the old-seed re-run with the values first reported (rounded as in S19)."""
    ok = True
    for s in scens:
        for p in progs:
            A = _load(tag_of(s, p, old=True), n_total, chunk, runs_root, old=True, required=False)
            if A is None:
                continue
            for strat, key in (('all', s), ('top20', s + '_top20')):
                rep = REPORTED_OLD_SEEDS.get(key, {}).get(p)
                if rep is None:
                    continue
                r = A.rates(strat)
                good = round(r['colos'], 2) == rep[0] and round(r['death']) == rep[1]
                print(f"  {s:8s} {strat:5s} {p:26s} colos {r['colos']:.3f} deaths {r['death']:7.1f}  "
                      f"(reported {rep[0]:.2f} / {rep[1]})  {'OK' if good else 'MISMATCH'}")
                ok = ok and good
    print('old-seed check:', 'all reproduced' if ok else 'NOT reproduced')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--check-old-seeds', action='store_true',
                    help='run/compare on the estimation seeds to verify the implementation (not a result)')
    ap.add_argument('--scenarios', default=','.join(SCENARIOS))
    ap.add_argument('--arms', default=','.join(PROGRAMMES))
    ap.add_argument('--n', type=int, default=400_000)
    ap.add_argument('--chunk', type=int, default=CHUNK, help='persons per chunk (50,000 for every result)')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--no-full-extra', action='store_true', help='do not run the full-attendance lambda 0.001189 arm')
    ap.add_argument('--with-standard', action='store_true',
                    help='also run the standard full-attendance arms (normally produced by the main queue)')
    ap.add_argument('--runs-root', default=None, help='testing only: chunk root instead of results/dp/runs')
    ap.add_argument('--out-dir', default=RES, help='testing only: where the JSON/MD go')
    a = ap.parse_args()
    scens = [s for s in a.scenarios.split(',') if s]
    progs = [p for p in a.arms.split(',') if p]
    if a.check_old_seeds:
        if a.run:
            run(jobs_for(scens, progs, a.n, a.chunk, old=True, runs_root=a.runs_root), a.workers)
        check_old_seeds(a.n, scens, progs, a.chunk, a.runs_root)
        return
    if a.run:
        run(jobs_for(scens, progs, a.n, a.chunk, runs_root=a.runs_root, full_extra=not a.no_full_extra,
                     with_standard=a.with_standard), a.workers)
    if a.analyse:
        analyse(a.n, a.chunk, a.runs_root, a.out_dir, tuple(scens), tuple(progs))


if __name__ == '__main__':
    main()
