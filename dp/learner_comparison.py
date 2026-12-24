"""Model-free learners against the MOMDP frontier, on the same persons
(manuscript Table 4, Fig. 4A, Supplementary Tables S20 and S22).

The learners' code base is vendored in cmost_rl/ (package cmost_rl/cmost_rl,
final policies in cmost_rl/results/policies). Its engine is the engine of this
repository plus hooks that are inactive here, and it seeds the random-number
generator in the same way, so a learner policy simulated on the chunk seeds of
engine_runner.BASE_SEED meets exactly the evaluation persons of the MOMDP arms.
`--check` verifies that person by person on the no-screening arm.

Every learner policy is therefore simulated on the 1,000,000 evaluation
persons (20 chunks of 50,000), none of which contributed to the MOMDP's
estimation cohorts or to the learners' training, and every learner-versus-MOMDP
contrast is paired at the chunk level:

  delta vs the MOMDP arm nearest in volume
      learner - MOMDP arm in CRC deaths and diagnoses per 100,000,
      colonoscopies per person and life-years per 1000; mean and SE over the
      20 chunk pairs (the person-level paired SE of the death contrast is
      kept as a check). The partner is the frontier arm nearest in
      colonoscopies per person.
  extra colonoscopies for MOMDP mortality
      learner colonoscopies - colonoscopies of the MOMDP frontier at the
      learner's mortality (linear interpolation of volume in deaths between
      the two frontier arms that bracket that mortality), and that difference
      as a percentage of the frontier volume.

The frontier is the set of MOMDP arms run on the 1,000,000 evaluation persons:
the cap-1500 policies (lambda 0.001561, 0.001189, 0.00107, 0.00101, 0.00069,
0.000525) extended to lower volume by the cap-600 lambda-grid policies at
lambda 0.00205, 0.002691 and 0.003534.

Supplementary Table S20 (neural fitted-Q refits) is evaluated on the same
evaluation persons by cmost_rl/experiments/e1d_nfq_sensitivity.py and
compared with the MOMDP arms in the same way.

The learners' own seeds are 30260914 + ... (training) and 20260914 + 1000 i
(+ 500 in some scripts; in-training evaluation, iteration choice, exit
values); assert_learner_seeds_disjoint guards the evaluation seeds against
both families.

FIRST_REPORTED keeps the learners' results as first reported, on the chunk
seeds of the estimation cohorts (ESTIMATION_BASE_SEED), for comparison only.
--self-check feeds the frontier of that manuscript version through the
interpolation and compares the 'extra colonoscopies' with the values printed
there; it validates the interpolation only.

python -m dp.learner_comparison --run --workers 6      # 25 arms x 1,000,000 persons
python -m dp.learner_comparison --check                # same persons as the MOMDP arms?
python -m dp.learner_comparison --analyse              # results/dp/learner_comparison.{json,md}
python -m dp.learner_comparison --self-check
python -m dp.learner_comparison --crosscheck DIR       # chunks of another machine, same tags
With --chunks k (k < 20) --analyse writes learner_comparison_partial.{json,md} instead.
"""
from __future__ import annotations

import argparse
import hashlib
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .common import RES, ROOT, RUNS
from .engine_runner import chunk_seeds, assert_eval_seeds_disjoint

N_CHUNK = 50_000
RL_ROOT = os.path.join(ROOT, 'cmost_rl')
RL_ENGINE = os.path.join(RL_ROOT, 'cmost_rl', 'engine')
RL_POLICIES = os.path.join(RL_ROOT, 'results', 'policies')
RL_SENS = os.path.join(RL_ROOT, 'results', 'e1d_nfq_sensitivity.json')
RL_NONE_TAG = 'rl_none'
# Supplementary Table S20: (configuration, lambda) pairs of cmost_rl/experiments/e1d_nfq_sensitivity.py
S20_CONFIGS = ('base (E1c)', 'wide (256 units)', 'long (3000 steps)', 'wide + long, lr 1e-3',
               'support n_min = 10', 'support n_min = 200')
S20_EXPECTED = [(c, l) for c in S20_CONFIGS for l in (0.001189, 0.001561, 0.00205)] + \
               [('init seed 1', 0.001561), ('init seed 2', 0.001561)]


def _pol(name):
    return os.path.join(RL_POLICIES, name)


# (method, objective, lambda, replicate, policy file); replicate 0 of the deaths-only learners is the Table 4 run
LEARNER_POLICIES = [
    ('Fitted-Q', 'deaths + 0.415 dx', 0.0065, 0, 'fqi_lam0.0065_winc0.415_it1.npz'),
    ('Fitted-Q', 'deaths + 0.415 dx', 0.0045, 0, 'fqi_lam0.0045_winc0.415_it2.npz'),
    ('Fitted-Q', 'deaths + 0.415 dx', 0.003, 0, 'fqi_lam0.003_winc0.415_it2.npz'),
    ('Fitted-Q', 'deaths + 0.415 dx', 0.0022, 0, 'fqi_lam0.0022_winc0.415_it0.npz'),
    ('Fitted-Q', 'deaths + 0.415 dx', 0.0015, 0, 'fqi_lam0.0015_winc0.415_it1.npz'),
    ('Paired-rollout policy iteration', 'deaths + 0.415 dx', None, 0, 'smdp4_lam0.003_it7.json'),
]
for _rep, _sfx in ((0, ''), (1, '_s1'), (2, '_s2')):
    for _lam in (0.00205, 0.001561, 0.001189):
        LEARNER_POLICIES.append(('Fitted-Q', 'deaths only', _lam, _rep, f'aiim_e1b{_sfx}_lam{_lam:g}_deaths_final_it0.npz'))
    for _lam in (0.00205, 0.001561, 0.001189):
        LEARNER_POLICIES.append(('Neural fitted-Q', 'deaths only', _lam, _rep,
                                 f'aiim_e1c{_sfx}_nfq_lam{_lam:g}_deaths_final_it0.npz'))

# MOMDP arms on the evaluation persons (1,000,000 each): (lambda, tag, cap)
FRONTIER_ARMS = [
    (0.003534, 'c6b_death_lam0.003534', 600), (0.002691, 'c6b_death_lam0.002691', 600),
    (0.00205, 'c6b_death_lam0.00205', 600),
    (0.001561, 'dp_death_lam0.001561_q10y', 1500), (0.001189, 'dp_death_lam0.001189_surv', 1500),
    (0.00107, 'dp_death_lam0.00107_us', 1500), (0.00101, 'dp_death_lam0.00101_us', 1500),
    (0.00069, 'dp_death_lam0.00069_q5y', 1500), (0.000525, 'dp_death_lam0.000525_q5y', 1500),
]
HEADLINE_LAM = 0.001561
Q10Y_TAG = 'q10y'
# fixed schedules of manuscript Table 4 (exhaustive in-model search), on the same evaluation chunks
FIXED_SCHEDULES = [('best 54/64/74', 'bestfixed_q10y_54_64_74'), ('best 48--78', 'bestfixed_q5y_48_54_60_66_72_78')]

# Results as first reported (learners simulated on the estimation-seed persons): for comparison only.
#   (method, objective, lambda, replicate): (colonoscopies/person, CRC deaths/100k)
FIRST_REPORTED = {
    ('Fitted-Q', 'deaths + 0.415 dx', 0.0065, 0): (1.437, 1153.2), ('Fitted-Q', 'deaths + 0.415 dx', 0.0045, 0): (2.138, 977.2),
    ('Fitted-Q', 'deaths + 0.415 dx', 0.003, 0): (2.846, 877.2), ('Fitted-Q', 'deaths + 0.415 dx', 0.0022, 0): (3.388, 811.9),
    ('Fitted-Q', 'deaths + 0.415 dx', 0.0015, 0): (4.089, 770.0),
    ('Paired-rollout policy iteration', 'deaths + 0.415 dx', None, 0): (2.289, 956.0),
    ('Fitted-Q', 'deaths only', 0.001189, 0): (3.627, 787.6), ('Fitted-Q', 'deaths only', 0.001189, 1): (3.706, 793.6),
    ('Fitted-Q', 'deaths only', 0.001189, 2): (3.789, 803.1), ('Fitted-Q', 'deaths only', 0.001561, 0): (3.474, 818.5),
    ('Fitted-Q', 'deaths only', 0.001561, 1): (2.859, 868.2), ('Fitted-Q', 'deaths only', 0.001561, 2): (3.086, 837.9),
    ('Fitted-Q', 'deaths only', 0.00205, 0): (2.613, 903.3), ('Fitted-Q', 'deaths only', 0.00205, 1): (2.716, 876.8),
    ('Fitted-Q', 'deaths only', 0.00205, 2): (2.388, 934.5),
    ('Neural fitted-Q', 'deaths only', 0.001189, 0): (4.629, 827.8), ('Neural fitted-Q', 'deaths only', 0.001189, 1): (5.145, 818.8),
    ('Neural fitted-Q', 'deaths only', 0.001189, 2): (4.864, 873.4), ('Neural fitted-Q', 'deaths only', 0.001561, 0): (2.695, 998.3),
    ('Neural fitted-Q', 'deaths only', 0.001561, 1): (2.810, 1055.1), ('Neural fitted-Q', 'deaths only', 0.001561, 2): (3.580, 987.7),
    ('Neural fitted-Q', 'deaths only', 0.00205, 0): (1.919, 1148.7), ('Neural fitted-Q', 'deaths only', 0.00205, 1): (2.537, 1022.6),
    ('Neural fitted-Q', 'deaths only', 0.00205, 2): (2.630, 1038.5),
}
# frontier and 'extra colonoscopies' of that first report, for --self-check only
FRONTIER_FIRST_REPORTED = [(0.003534, 1.0817, 1168.1), (0.002691, 1.809, 977.7), (0.00205, 1.962, 946.3),
                           (0.001561, 2.2885, 899.8), (0.001189, 2.8744, 818.1), (0.00107, 3.2825, 773.0),
                           (0.00101, 3.6570, 760.7), (0.00069, 4.5857, 682.5), (0.000525, 5.2699, 668.9)]
EXTRA_FIRST_REPORTED = {('Fitted-Q', 'deaths + 0.415 dx', 0.0065): (0.30, 26),
                        ('Fitted-Q', 'deaths + 0.415 dx', 0.0045): (0.33, 18), ('Fitted-Q', 'deaths + 0.415 dx', 0.003): (0.40, 16),
                        ('Fitted-Q', 'deaths + 0.415 dx', 0.0022): (0.46, 16), ('Fitted-Q', 'deaths + 0.415 dx', 0.0015): (0.72, 21),
                        ('Paired-rollout policy iteration', 'deaths + 0.415 dx', None): (0.37, 20),
                        ('Fitted-Q', 'deaths only', 0.00205): (0.35, 15), ('Fitted-Q', 'deaths only', 0.001561): (0.60, 21),
                        ('Fitted-Q', 'deaths only', 0.001189): (0.48, 15), ('Neural fitted-Q', 'deaths only', 0.00205): (0.76, 66),
                        ('Neural fitted-Q', 'deaths only', 0.001561): (0.96, 56), ('Neural fitted-Q', 'deaths only', 0.001189): (1.82, 65)}


# ---------------------------------------------------------------------------
# Engine runs of the learner policies on the evaluation persons
# ---------------------------------------------------------------------------
def learner_tag(policy_file):
    return 'rl_' + os.path.splitext(os.path.basename(policy_file))[0]


def chunk_paths(tag, n_chunks=20, runs=RUNS):
    return [os.path.join(runs, tag, f'seed{s}_n{N_CHUNK}.npz') for s in chunk_seeds(n_chunks)]


def assert_learner_seeds_disjoint(seeds):
    """Guard: an evaluation seed must not be a seed of the learners' own runs (training from 30260914,
    in-training evaluation, iteration choice and exit values on 20260914 (+ 500) + 1000 i)."""
    bad = [int(s) for s in seeds if int(s) >= 30_260_914 or int(s) % 1000 in (914, 414)]
    if bad:
        raise ValueError(f"evaluation seeds overlap the learners' own seeds: {bad[:3]} ...")


def _use_learner_engine():
    """Put the learners' code base first on sys.path. Its engine module has the name of this
    repository's (NumberCrunching_policy), so a process must import only one of them."""
    for pth in (RL_ROOT, RL_ENGINE):
        while pth in sys.path:
            sys.path.remove(pth)
        sys.path.insert(0, pth)
    mod = sys.modules.get('NumberCrunching_policy')
    if mod is not None and os.path.dirname(os.path.abspath(mod.__file__)) != os.path.abspath(RL_ENGINE):
        raise RuntimeError('this process has already imported the MOMDP engine module')


def learner_arm(policy_path):
    """Engine arm (greedy, full attendance) of a saved learner policy."""
    _use_learner_engine()
    if policy_path.endswith('.json'):
        from cmost_rl.smdp import SMDPPolicy
        sp, _ = SMDPPolicy.load(policy_path)
        return dict(kind='smdp', policy=sp.to_dict(), p_branch=0.0, adherence=1.0)
    from cmost_rl.agents.tabular_fqi import load_policy, spec_kwargs
    pol = load_policy(policy_path)
    return dict(kind='table', spec=spec_kwargs(pol['spec']), table=pol['table'], eps=0.0, p_random=0.0, adherence=1.0)


def learner_jobs(arm, tag, n_chunks=20, runs=RUNS):
    seeds = chunk_seeds(n_chunks)
    assert_eval_seeds_disjoint(seeds)
    assert_learner_seeds_disjoint(seeds)
    return [dict(arm=arm, seed=int(s), n=N_CHUNK, out_path=p) for s, p in zip(seeds, chunk_paths(tag, n_chunks, runs))]


def _run_learner_chunk(job):
    _use_learner_engine()
    import NumberCrunching_policy as engine          # the module run_chunk will use: the learners' engine
    assert os.path.dirname(os.path.abspath(engine.__file__)) == os.path.abspath(RL_ENGINE), engine.__file__
    from cmost_rl import env as RLENV
    return RLENV.run_chunk(job)


def run_learner_jobs(jobs, workers=6, verbose=True):
    todo = [j for j in jobs if not os.path.exists(j['out_path'])]
    if verbose:
        print(f'[learners] {len(jobs) - len(todo)} cached, {len(todo)} to run, workers={workers}', flush=True)
    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_learner_chunk, j): j for j in todo}
            for i, f in enumerate(as_completed(futs)):
                f.result()
                if verbose:
                    print(f'  [{i + 1}/{len(todo)}] {os.path.relpath(futs[f]["out_path"], RUNS)} ({time.time() - t0:.0f}s)', flush=True)
    return [j['out_path'] for j in jobs]


def run(workers=6, n_chunks=20):
    jobs = learner_jobs({'kind': 'none'}, RL_NONE_TAG, n_chunks)
    for _, _, _, _, f in LEARNER_POLICIES:
        jobs += learner_jobs(learner_arm(_pol(f)), learner_tag(f), n_chunks)
    run_learner_jobs(jobs, workers)


# ---------------------------------------------------------------------------
# Chunk statistics (chunks written by either code base)
# ---------------------------------------------------------------------------
def _person_arrays(path):
    z = np.load(path, allow_pickle=True)
    s = json.loads(str(z['summary']))
    n = int(s['n'])
    dy = z['death_year'][:n].astype(int)
    if 'death_cause' in z.files:                                  # the learners' code base
        crc = (z['death_cause'][:n] == 2) & (z['death_time'][:n] >= 40)
        dx = z['dx_year'][:n] > 0
    else:                                                         # dp.engine_runner
        crc = z['crc_death'][:n] & (dy >= 40)
        dx = z['diagnosed'][:n]
    return dict(seed=int(s['seed']), n=n, crc=crc, dx=dx, death_year=dy, colos=z['n_policy_colo'][:n].astype(int),
                dx_year=z['dx_year'][:n].astype(int), sex=z['sex'][:n].astype(int), risk=z['risk'][:n].astype(np.float32),
                death_time=z['death_time'][:n].astype(np.float32), dx_stage=z['dx_stage'][:n].astype(int),
                total_colos=z['n_total_colo'][:n].astype(int))


def chunk_rows(paths):
    rows = []
    for p in paths:
        a = _person_arrays(p)
        persons = hashlib.sha1(a['sex'].astype(np.int8).tobytes() + a['risk'].astype(np.float32).tobytes()).hexdigest()
        rows.append(dict(seed=a['seed'], n=a['n'], death=int(a['crc'].sum()), dx=int(a['dx'].sum()),
                         colos=int(a['colos'].sum()), ly=float(np.maximum(a['death_year'] - 1 - 40, 0).sum()),
                         persons=persons,                     # sex and risk of every person, in order
                         crc=np.packbits(a['crc'])))          # per-person death indicator, for the person-level SE
    return rows


def chunk_fingerprint(rows):
    """What the chunks of an arm contain (seed, persons, deaths, diagnoses, colonoscopies per chunk): the
    replay record and the analysis both store it, so that a table row can be tied to the chunks replayed."""
    return hashlib.sha1(json.dumps([[int(r['seed']), int(r['n']), int(r['death']), int(r['dx']), int(r['colos'])]
                                    for r in rows]).encode()).hexdigest()


def file_sha1(path):
    with open(path, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest()


def summarise(rows):
    n = sum(r['n'] for r in rows)
    v = np.array([r['death'] / r['n'] * 1e5 for r in rows])
    return dict(n=n, n_chunks=len(rows), colos=sum(r['colos'] for r in rows) / n,
                deaths=sum(r['death'] for r in rows) / n * 1e5, dx=sum(r['dx'] for r in rows) / n * 1e5,
                life_years_from40=sum(r['ly'] for r in rows) / n,
                deaths_se_chunk=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float('nan'))


_SCALE = dict(death=1e5, dx=1e5, colos=1.0, ly=1000.0)


def paired(rows_a, rows_b):
    """A - B over chunk pairs: deaths and diagnoses per 100,000, colonoscopies per person, life-years per 1000."""
    assert [r['seed'] for r in rows_a] == [r['seed'] for r in rows_b], 'arms are not on the same chunks'
    assert [r['n'] for r in rows_a] == [r['n'] for r in rows_b]
    assert [r['persons'] for r in rows_a] == [r['persons'] for r in rows_b], 'arms are not on the same persons'
    out = {}
    for k, sc in _SCALE.items():
        d = np.array([(a[k] - b[k]) / a['n'] * sc for a, b in zip(rows_a, rows_b)])
        out[k] = (float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float('nan'))
    # check on the chunk-level SE of the death contrast: SE of the mean of the per-person differences
    d = np.concatenate([np.unpackbits(a['crc'])[:a['n']].astype(np.int8) - np.unpackbits(b['crc'])[:b['n']].astype(np.int8)
                        for a, b in zip(rows_a, rows_b)])
    out['death_se_person'] = float(d.std(ddof=1) / np.sqrt(len(d)) * 1e5)
    return out


def frontier_volume_at(deaths, frontier):
    """Colonoscopies per person of the frontier at a given mortality.
    frontier: list of (lam, colos, deaths). Linear interpolation of volume in
    deaths between the two adjacent frontier arms (in order of volume) whose
    mortalities bracket `deaths`. An arm with more deaths than an arm of
    lower volume is dominated and left out, so the frontier used is
    monotone. Returns (volume, (lam_lo, lam_hi)) or (None, None) outside the
    frontier's range."""
    pts = []
    for r in sorted(frontier, key=lambda r: r[1]):
        if not pts or r[2] < pts[-1][2]:
            pts.append(r)
    for a, b in zip(pts[:-1], pts[1:]):
        hi, lo = max(a[2], b[2]), min(a[2], b[2])
        if lo <= deaths <= hi and a[2] != b[2]:
            w = (a[2] - deaths) / (a[2] - b[2])
            return a[1] + w * (b[1] - a[1]), (a[0], b[0])
    return None, None


def extra_colos(colos, deaths, frontier):
    v, br = frontier_volume_at(deaths, frontier)
    out = dict(frontier_volume_at_mortality=v, frontier_bracket_lams=br,
               extra_colos=(colos - v) if v is not None else None,
               extra_colos_pct=(100 * (colos - v) / v) if v is not None else None)
    if v is None:
        # outside the frontier's mortality range. Above its highest mortality the frontier's volume is
        # below that of its lowest-volume arm, so colos - (that volume) is a lower bound of the extra.
        low = min(frontier, key=lambda r: r[1])
        if deaths > low[2]:
            out['extra_colos_lower_bound'] = colos - low[1]
            out['extra_colos_pct_lower_bound'] = 100 * (colos - low[1]) / low[1]
    return out


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
_IDENTITY_FIELDS = ('crc', 'dx', 'death_year', 'death_time', 'dx_year', 'dx_stage', 'sex', 'risk', 'colos', 'total_colos')

def check_population(n_chunks=20):
    """The learners' engine on the evaluation seeds against the MOMDP's: the no-screening arm, person by person."""
    a_paths, b_paths = chunk_paths(RL_NONE_TAG, n_chunks), chunk_paths('none', n_chunks)
    fields = _IDENTITY_FIELDS
    same, n = [], 0
    for pa, pb in zip(a_paths, b_paths):
        a, b = _person_arrays(pa), _person_arrays(pb)
        ok = a['seed'] == b['seed'] and all(np.array_equal(a[k], b[k]) for k in fields)
        same.append(bool(ok)); n += a['n']
    res = dict(arm='no screening', fields=list(fields), persons=n, chunks=len(same), chunks_identical=int(sum(same)),
               population_identical=bool(all(same)))
    print(f"[check] no-screening arm, learners' engine vs MOMDP engine on the evaluation seeds: "
          f"{res['chunks_identical']}/{res['chunks']} chunks identical person by person ({n} persons)")
    return res


def replay(n_chunks=20, tags=None):
    """Which policy produced a chunk? A learner chunk does not name its policy file, and existing chunks are
    reused, so the recorded decisions of every table policy's chunks are re-derived here from the policy
    file's action table and the logged colonoscopy findings (0 mismatches = the chunks are this table's).
    Covers the 23 table policies of LEARNER_POLICIES and the 20 neural refits of Table S20; for the interval
    policy, whose chunks record the policy they ran, the record is compared with the policy file.
    Only a replay of all 44 policies on all 20 chunks is written to learner_replay.json."""
    _use_learner_engine()
    from cmost_rl.obs import ObsSpec, TAU_NEVER
    items = [(learner_tag(f), _pol(f)) for _, _, _, _, f in LEARNER_POLICIES]
    if os.path.exists(RL_SENS):
        with open(RL_SENS) as f:
            items += [(r['tag'], os.path.join(ROOT, r['policy'])) for r in json.load(f)['rows']]
    n_expected = len(LEARNER_POLICIES) + len(S20_EXPECTED)
    res = {}
    for tag, pol_path in items:
        if tags is not None and tag not in tags:
            continue
        if pol_path.endswith('.json'):                               # interval policy: recorded in the chunk summary
            with open(pol_path) as f:
                want = json.load(f)['policy']
            paths = [q for q in chunk_paths(tag, n_chunks) if os.path.exists(q)]
            arm = dict(kind='smdp', policy=want, p_branch=0.0, adherence=1.0)   # greedy, full attendance
            other = sum(json.loads(str(np.load(q, allow_pickle=True)['summary']))['arm'] != arm for q in paths)
            res[tag] = dict(policy=os.path.basename(pol_path), policy_sha1=file_sha1(pol_path), chunks=len(paths),
                            chunks_fingerprint=chunk_fingerprint(chunk_rows(paths)), decisions=None, mismatches=int(other),
                            compared='arm recorded in the chunk summary')
            print(f"[replay] {tag:48s} {len(paths):2d} chunks, {other} with another interval policy recorded", flush=True)
            continue
        z = np.load(pol_path, allow_pickle=False)
        table, spec = z['table'].astype(np.int8), ObsSpec(**json.loads(str(z['spec'])))
        mism = dec = chunks = 0
        used = []
        for path in chunk_paths(tag, n_chunks):
            if not os.path.exists(path):
                continue
            c = np.load(path, allow_pickle=True)
            arm = json.loads(str(c['summary']))['arm']                # greedy, full attendance
            assert (arm['kind'], arm['eps'], arm['p_random'], arm['adherence']) == ('table', 0.0, 0.0, 1.0), (tag, path, 'not a greedy run')
            used.append(path)
            act, ds, sex = c['act'], c['dstate'], c['sex'].astype(int)
            n = act.shape[1]
            lz, ly, lo = c['log_z'].astype(int), c['log_y'].astype(int), c['log_o'].astype(int)
            found = np.full((act.shape[0], n), -9, np.int8)          # finding of the colonoscopy of (year, person)
            found[ly - 40, lz] = lo
            last_year = np.full(n, -1000); last = np.zeros(n, int); nc = np.zeros(n, int)
            npos = np.zeros(n, int); worst = np.zeros(n, int); diag = np.zeros(n, bool)
            for r in range(act.shape[0]):
                y = 40 + r
                active = act[r] != -1
                diag |= active & np.isin(ds[r], (11, 12, 13, 14))    # diagnosed: no further screening
                tau = np.where(last_year == -1000, TAU_NEVER, np.minimum(y - last_year, spec.tau_cap))
                expected = np.where(diag, 0, table[spec.encode(y, sex, tau, last, nc, npos, worst, 0)])
                mism += int((expected[active] != act[r][active]).sum()); dec += int(active.sum())
                scr = active & (act[r] == 1)
                o = found[r].astype(int)
                assert not (scr & (o == -9)).any(), (tag, path, 'colonoscopy without a logged finding')
                cancer = scr & (o == -1)
                diag |= cancer
                ok = scr & ~cancer
                last_year[ok] = y; last[ok] = o[ok]; nc[ok] += 1; npos[ok] += (o[ok] != 0)
                worst[ok] = np.maximum(worst[ok], o[ok])
            chunks += 1
        res[tag] = dict(policy=os.path.basename(pol_path), policy_sha1=file_sha1(pol_path), chunks=chunks,
                        chunks_fingerprint=chunk_fingerprint(chunk_rows(used)), decisions=dec, mismatches=mism)
        print(f"[replay] {tag:48s} {chunks:2d} chunks, {dec:10d} decisions, {mism} not the policy file's action", flush=True)
    ok = bool(res) and all(v['mismatches'] == 0 and v['chunks'] == n_chunks
                           and (v['decisions'] > 0 if 'compared' not in v else v['decisions'] is None) for v in res.values())
    complete = n_chunks == 20 and tags is None and len(res) == n_expected
    out = dict(n_chunks=n_chunks, policies=len(res), policies_expected=n_expected, complete=complete,
               all_chunks_are_their_policy_files=ok, by_tag=res)
    # a partial replay must not replace the record that the tables' check reads
    with open(os.path.join(RES, 'learner_replay.json' if complete else 'learner_replay_partial.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(f"[replay] {len(res)} of {n_expected} policies, {'every chunk reproduces its policy file' if ok else 'MISMATCH or missing chunks'}"
          + ('' if complete else ' (partial: not all policies or chunks)'))
    out['ok'] = ok and (complete or tags is not None or n_chunks != 20)
    return out


def crosscheck(other_runs, n_chunks=20):
    """Chunks of the same tags simulated elsewhere (e.g. on another server) against this machine's."""
    fields = _IDENTITY_FIELDS
    out = {}
    for d in sorted(glob.glob(os.path.join(other_runs, '*'))):
        tag = os.path.basename(d)
        same = []
        for s, mine in zip(chunk_seeds(n_chunks), chunk_paths(tag, n_chunks)):
            theirs = os.path.join(d, f'seed{s}_n{N_CHUNK}.npz')
            if os.path.exists(theirs) and os.path.exists(mine):
                a, b = _person_arrays(mine), _person_arrays(theirs)
                same.append(bool(all(np.array_equal(a[k], b[k]) for k in fields)))
        if same:
            out[tag] = dict(chunks_compared=len(same), chunks_identical=int(sum(same)))
            print(f'[crosscheck] {tag}: {sum(same)}/{len(same)} chunks identical person by person'
                  + ('' if len(same) == n_chunks else f' (only {len(same)} of {n_chunks} chunks on both sides)'))
    if not out:
        print('[crosscheck] no chunk of any tag found in', other_runs, '- the record is left as it was')
        return out
    path = os.path.join(RES, 'learner_crosscheck.json')
    with open(path, 'w') as f:
        json.dump(dict(other_runs=os.path.basename(os.path.normpath(other_runs)), fields=list(fields), tags=out), f, indent=1)
    print('saved', path)
    return out


def self_check():
    fr = FRONTIER_FIRST_REPORTED
    ok = True
    for (label, obj, lam, rep), (c, d) in FIRST_REPORTED.items():
        key = (label, obj, lam)
        if rep != 0 or key not in EXTRA_FIRST_REPORTED:
            continue
        r = extra_colos(c, d, fr)
        e, pct = EXTRA_FIRST_REPORTED[key]
        if r['extra_colos'] is None:
            print(f"  {label:32s} {obj:18s} lam {lam}: outside the printed frontier, not checkable"); continue
        good = abs(round(r['extra_colos'], 2) - e) < 0.011 and abs(round(r['extra_colos_pct']) - pct) <= 1
        ok = ok and good
        print(f"  {label:32s} {obj:18s} lam {lam}: extra {r['extra_colos']:+.3f} ({r['extra_colos_pct']:.1f}%)"
              f"  first reported {e:+.2f} ({pct}%)  {'OK' if good else 'MISMATCH'}")
    print('self-check:', 'interpolation reproduces the first-reported column' if ok else 'NOT reproduced')
    return ok


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def load_frontier(n_chunks=20):
    """MOMDP arms on the first n_chunks evaluation chunks: {lam: dict(rows, summary, cap, tag)}, missing tags."""
    arms, missing = {}, []
    for lam, tag, cap in FRONTIER_ARMS:
        paths = chunk_paths(tag, n_chunks)
        if not all(os.path.exists(p) for p in paths):
            missing.append(tag); continue
        rows = chunk_rows(paths)
        arms[lam] = dict(rows=rows, cap=cap, tag=tag, **summarise(rows))
    return arms, missing


def compare(rows, arms, q10y=None):
    """One arm against the MOMDP arms (and 10-yearly screening) on the same chunks."""
    s = summarise(rows)
    frontier = [(lam, a['colos'], a['deaths']) for lam, a in arms.items()]
    near = min(arms, key=lambda lam: abs(arms[lam]['colos'] - s['colos']))       # nearest frontier arm in volume
    out = dict(s, chunks_fingerprint=chunk_fingerprint(rows), nearest_lam=near, nearest_cap=arms[near]['cap'],
               vs_nearest=paired(rows, arms[near]['rows']),
               **extra_colos(s['colos'], s['deaths'], frontier))
    if HEADLINE_LAM in arms:
        out['vs_headline'] = paired(rows, arms[HEADLINE_LAM]['rows'])
    if q10y is not None:
        out['vs_q10y'] = paired(rows, q10y)
    return out


def _range(rows, key='extra_colos_pct'):
    v = [r[key] for r in rows if r.get(key) is not None]
    return dict(min=min(v), max=max(v), mean=float(np.mean(v)), n=len(v)) if v else None


def analyse_sensitivity(arms, n_chunks=20):
    """Supplementary Table S20: the neural refits of cmost_rl/experiments/e1d_nfq_sensitivity.py."""
    if not os.path.exists(RL_SENS):
        return None
    with open(RL_SENS) as f:
        sens = json.load(f)
    rows_out, not_run = [], []
    for r in sens['rows']:
        paths = chunk_paths(r['tag'], n_chunks)
        if not all(os.path.exists(p) for p in paths):
            not_run.append(r['tag']); continue
        rows_out.append(dict(configuration=r['config'], lam=r['lam'], fit_seconds=r['fit_seconds'],
                             fit_threads=r.get('threads'), tag=r['tag'], policy=r.get('policy'),
                             **compare(chunk_rows(paths), arms)))
    have = {(r['configuration'], r['lam']) for r in rows_out}
    order = {k: i for i, k in enumerate(S20_EXPECTED)}
    rows_out.sort(key=lambda r: order.get((r['configuration'], r['lam']), 99))
    not_fitted = [list(k) for k in S20_EXPECTED if k not in {(r['config'], r['lam']) for r in sens['rows']}]
    return dict(n_chunks=n_chunks, persons=n_chunks * N_CHUNK, rows=rows_out, refits_not_run=not_run,
                refits_not_fitted=not_fitted,
                complete=bool(n_chunks == 20 and have == set(S20_EXPECTED) and len(rows_out) == len(S20_EXPECTED)))


def analyse(n_chunks=20):
    arms, missing = load_frontier(n_chunks)
    none_rows = chunk_rows(chunk_paths('none', n_chunks))
    out = dict(note='learner policies simulated on the evaluation persons of the MOMDP arms '
                    '(engine_runner.BASE_SEED); every contrast is paired at the chunk level',
               persons=n_chunks * N_CHUNK, seeds=chunk_seeds(n_chunks),
               population_check=check_population(n_chunks),
               no_screening=summarise(none_rows),
               frontier=[dict(lam=l, cap=a['cap'], colos=a['colos'], deaths=a['deaths'], dx=a['dx'],
                              deaths_se_chunk=a['deaths_se_chunk']) for l, a in arms.items()],
               missing_frontier_arms=missing)
    q10_paths = chunk_paths(Q10Y_TAG, n_chunks)
    q10y = chunk_rows(q10_paths) if all(os.path.exists(p) for p in q10_paths) else None
    out['fixed_schedules'] = []
    for name, tag in FIXED_SCHEDULES:                                # the fixed-schedule rows of Table 4
        paths = chunk_paths(tag, n_chunks)
        if all(os.path.exists(p) for p in paths):
            out['fixed_schedules'].append(dict(name=name, tag=tag, **compare(chunk_rows(paths), arms)))
    rows, not_run = [], []
    for method, obj, lam, rep, f in LEARNER_POLICIES:
        paths = chunk_paths(learner_tag(f), n_chunks)
        if not all(os.path.exists(p) for p in paths):
            not_run.append(f); continue
        r = compare(chunk_rows(paths), arms, q10y)
        fc, fd = FIRST_REPORTED[(method, obj, lam, rep)]
        rows.append(dict(method=method, objective=obj, lam=lam, replicate=rep, policy=f, tag=learner_tag(f),
                         first_reported=dict(colos=fc, deaths=fd), **r))
    out['policies'] = rows
    out['policies_not_run'] = not_run
    t4 = [r for r in rows if r['replicate'] == 0]
    s22 = [r for r in rows if r['objective'] == 'deaths only']
    out['table4'] = [r['tag'] for r in t4]
    out['s22'] = [r['tag'] for r in s22]

    summ = {}
    summ['table4_fittedq_original_pct'] = _range([r for r in t4 if r['method'] == 'Fitted-Q' and r['objective'] != 'deaths only'])
    summ['table4_fittedq_deaths_only_pct'] = _range([r for r in t4 if r['method'] == 'Fitted-Q' and r['objective'] == 'deaths only'])
    summ['table4_neural_pct'] = _range([r for r in t4 if r['method'] == 'Neural fitted-Q'])
    summ['s22_tabular_pct'] = _range([r for r in s22 if r['method'] == 'Fitted-Q'])
    summ['s22_neural_pct'] = _range([r for r in s22 if r['method'] == 'Neural fitted-Q'])
    summ['s22_all_delta_deaths_positive'] = all(r['vs_nearest']['death'][0] > 0 for r in s22) if s22 else None
    summ['s22_min_delta_deaths_in_se'] = min((r['vs_nearest']['death'][0] / r['vs_nearest']['death'][1] for r in s22), default=None)
    summ['s22_min_delta_deaths_in_person_se'] = min((r['vs_nearest']['death'][0] / r['vs_nearest']['death_se_person'] for r in s22),
                                                    default=None)
    summ['all_delta_deaths_positive'] = all(r['vs_nearest']['death'][0] > 0 for r in rows) if rows else None
    summ['max_ratio_person_to_chunk_se'] = max((r['vs_nearest']['death_se_person'] / r['vs_nearest']['death'][1] for r in rows),
                                               default=None)
    out['summary'] = summ

    def se_summary(rs):
        """Chunk-level (20 pairs, 19 df) against person-level paired SE of the death contrast with the nearest arm."""
        if not rs:
            return None
        ch = np.array([r['vs_nearest']['death'][1] for r in rs]); pe = np.array([r['vs_nearest']['death_se_person'] for r in rs])
        d = np.array([r['vs_nearest']['death'][0] for r in rs])
        return dict(n=len(rs), chunk_se=[float(ch.min()), float(ch.max())], person_se=[float(pe.min()), float(pe.max())],
                    person_over_chunk=[float((pe / ch).min()), float((pe / ch).max())], n_person_larger=int((pe > ch).sum()),
                    min_abs_delta_in_chunk_se=float(np.abs(d / ch).min()), min_abs_delta_in_person_se=float(np.abs(d / pe).min()))
    summ['death_se_table4_s22'] = se_summary(rows)

    sens = analyse_sensitivity(arms, n_chunks)
    out['s20_complete'] = bool(sens is not None and sens['complete'])
    summ['extra_colos_out_of_frontier_range'] = [r['tag'] for r in rows + (sens['rows'] if sens else [])
                                                 if r['extra_colos'] is None]
    if sens is not None:
        out['s20'] = sens
        summ['death_se_s20'] = se_summary(sens['rows'])
        summ['s20_all_pct'] = _range(sens['rows'])
        # the configuration that was best in the first report; named before these refits were evaluated
        summ['s20_wide_long_pct'] = _range([r for r in sens['rows'] if r['configuration'].startswith('wide + long')])
        by_cfg = {}
        for r in sens['rows']:
            if r['configuration'].startswith('init'):
                continue
            by_cfg.setdefault(r['configuration'], []).append(r)
        summ['s20_pct_by_configuration'] = {c: _range(v) for c, v in by_cfg.items()}
        summ['s20_init_seed_pct_lam0.001561'] = [r['extra_colos_pct'] for r in sens['rows'] if r['lam'] == 0.001561
                                                   and r['configuration'].split(' ')[0] in ('base', 'init')]
        summ['s20_all_delta_deaths_positive'] = all(r['vs_nearest']['death'][0] > 0 for r in sens['rows']) if sens['rows'] else None
    # a partial analysis must not replace the result file the manuscript's figures and tables read
    complete = n_chunks == 20 and not missing and not not_run and q10y is not None \
        and len(out['fixed_schedules']) == len(FIXED_SCHEDULES) and sens is not None and sens['complete']
    path = os.path.join(RES, 'learner_comparison.json' if complete else 'learner_comparison_partial.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1, default=float)

    def pm(x, d=1):
        return f'{x[0]:+.{d}f} ± {x[1]:.{d}f}'

    def fmt(r):
        e = (f"> {r['extra_colos_lower_bound']:+.2f} (> {r['extra_colos_pct_lower_bound']:.0f}%)" if 'extra_colos_lower_bound' in r
             else '--') if r['extra_colos'] is None else f"{r['extra_colos']:+.2f} ({r['extra_colos_pct']:.0f}%)"
        v = r['vs_nearest']
        return (f"{r['colos']:.3f} | {r['deaths']:.1f} | {r['dx']:.1f} | {pm(v['death'])} vs {r['nearest_lam']:g} "
                f"({v['colos'][0]:+.2f}) | {pm(v['dx'])} | {e}")
    L = ['# Model-free learners vs the MOMDP frontier, on the evaluation persons', '',
         f"Learner policies and MOMDP arms on the same {out['persons']:,} persons; contrasts are learner - MOMDP, "
         'mean ± SE over chunk pairs.', '',
         f"No-screening arm identical person by person in both engines: {out['population_check']['population_identical']} "
         f"({out['population_check']['chunks_identical']}/{out['population_check']['chunks']} chunks); "
         f"no-screening CRC deaths {out['no_screening']['deaths']:.1f} per 100,000.", '',
         'Frontier (lambda: colonoscopies / deaths per 100,000): '
         + '; '.join(f"{a['lam']:g}: {a['colos']:.3f} / {a['deaths']:.1f}" for a in out['frontier']), '',
         '## Table 4', '',
         '| method | lambda | colos | deaths | dx | delta deaths vs nearest-volume MOMDP (delta colos) | delta dx | extra colos |',
         '|---|---|---|---|---|---|---|---|']
    L += [f"| {r['method']} ({r['objective']}) | {r['lam']} | " + fmt(r) + ' |' for r in t4]
    L += ['', '### Against the headline policy (lambda 0.001561)', '',
          '| method | lambda | delta colos | delta deaths | delta dx | delta life-years /1000 |', '|---|---|---|---|---|---|']
    L += [f"| {r['method']} ({r['objective']}) | {r['lam']} | {pm(r['vs_headline']['colos'], 3)} | {pm(r['vs_headline']['death'])} | "
          f"{pm(r['vs_headline']['dx'])} | {pm(r['vs_headline']['ly'])} |" for r in t4 if 'vs_headline' in r]
    L += ['', '## S22', '',
          '| learner | lambda | replicate | colos | deaths | dx | delta deaths (delta colos) | delta dx | extra colos |',
          '|---|---|---|---|---|---|---|---|---|']
    L += [f"| {r['method']} | {r['lam']} | {r['replicate']} | " + fmt(r) + ' |'
          for r in sorted(s22, key=lambda r: (r['method'] != 'Fitted-Q', r['lam'], r['replicate']))]
    if sens is not None:
        L += ['', f"## S20 ({sens['persons']:,} persons, the same persons and frontier)", '',
              '| configuration | lambda | fit (min) | colos | deaths | dx | delta deaths (delta colos) | delta dx | extra colos |',
              '|---|---|---|---|---|---|---|---|---|']
        L += [f"| {r['configuration']} | {r['lam']} | {r['fit_seconds'] / 60:.0f} | " + fmt(r) + ' |' for r in sens['rows']]
    L += ['', '## First reported (estimation-seed persons) vs evaluation persons', '',
          '| method | lambda | replicate | colos first / now | deaths first / now |', '|---|---|---|---|---|']
    L += [f"| {r['method']} ({r['objective']}) | {r['lam']} | {r['replicate']} | {r['first_reported']['colos']:.3f} / {r['colos']:.3f} | "
          f"{r['first_reported']['deaths']:.1f} / {r['deaths']:.1f} |" for r in rows]
    L += ['', '## Summary', '', '```', json.dumps(summ, indent=1), '```']
    md = path.replace('.json', '.md')
    with open(md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L)); print('saved', path, md)
    if missing:
        print('WARNING: frontier arms not yet run on the evaluation persons:', missing)
    if not_run:
        print('WARNING: learner policies not yet run on the evaluation persons:', not_run)
    if sens is None:
        print('WARNING: no neural refits (Supplementary Table S20):', RL_SENS, 'does not exist')
    elif not sens['complete']:
        print(f"WARNING: {len(sens['rows'])} of 20 neural refits analysed (s20_complete is false); not yet simulated:",
              sens['refits_not_run'], '; not yet fitted:', sens['refits_not_fitted'])
    if summ['extra_colos_out_of_frontier_range']:
        print("WARNING: mortality outside the frontier's range, no extra-colonoscopy figure (left out of the summary ranges):",
              summ['extra_colos_out_of_frontier_range'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--self-check', action='store_true')
    ap.add_argument('--crosscheck', metavar='DIR')
    ap.add_argument('--replay', action='store_true', help="re-derive every chunk's decisions from its policy file")
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--chunks', type=int, default=20)
    a = ap.parse_args()
    if a.run:
        run(a.workers, a.chunks)
    ok = True
    if a.check:
        ok &= bool(check_population(a.chunks)['population_identical'])
    if a.crosscheck:
        cc = crosscheck(a.crosscheck, a.chunks)
        ok &= bool(cc) and all(v['chunks_identical'] == v['chunks_compared'] == a.chunks for v in cc.values())
    if a.replay:
        ok &= bool(replay(a.chunks)['ok'])
    if a.self_check:
        ok &= self_check() is not False
    if a.analyse:
        analyse(a.chunks)
    if not ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
