"""Robustness to simulator misspecification (manuscript Table 5A).

The headline policy (lambda = 0.001561, estimated and solved on CMOST13) and
the fixed comparators chosen on CMOST13 (10-yearly 50/60/70 and the in-model
best fixed schedule 54/64/74) are simulated, unchanged, in engines in which
one CMOST13 parameter block is perturbed:

  onset125 : adenoma onset rate x 1.25           (new_polyp, all ages)
  prog125  : early and advanced progression x 1.25 (age_progression, all six polyp stages)
  det085   : colonoscopy detection x 0.85        (stage_variables['Colo_Detection'], polyps and cancers)
  rp0.75   : latent-risk spread compressed, individual_risk ** 0.75, rescaled to the pool mean
  rp0.5    : latent-risk spread compressed, individual_risk ** 0.5 (square root)

Only the function that prepares a chunk's parameters is wrapped; the engine
itself is untouched (the same construction as dp.clinical_checks'
compressed-risk engines). Every arm runs on the evaluation seeds
(engine_runner.BASE_SEED), which no estimation cohort uses, in its own
directory results/dp/runs/pert_<name>/<arm>.

--check-old-seeds re-runs arms on the seeds of the estimation cohorts
(results/dp/runs/oldseed_check/...) for one purpose only: to confirm that this
implementation reproduces the values of the manuscript version in which the
perturbed engines were first reported (run with other code, on those seeds).
Nothing from that directory enters a result file.

python -m dp.perturbed_engines --run --n 1000000 --workers 6
python -m dp.perturbed_engines --analyse --n 1000000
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

from .common import RES, ROOT, CMOST_PY
from .engine_runner import (run_chunk, job_list, load_chunk, aggregate, efficiency, estimation_chunk_seeds,
                            chunk_seeds, assert_eval_seeds_disjoint)

POL = os.path.join(RES, 'policies')
PERTURBATIONS = {
    'onset125': dict(label='Adenoma onset x1.25', new_polyp=1.25),
    'prog125': dict(label='Progression rates x1.25', age_progression=1.25),
    'det085': dict(label='Detection probabilities x0.85', colo_detection=0.85),
    'rp0.75': dict(label='Latent risk spread compressed (power 0.75)', risk_power=0.75),
    'rp0.5': dict(label='Latent risk spread compressed (square root)', risk_power=0.5),
}
ARMS = {
    'none': {'kind': 'none'},
    'q10y': {'kind': 'fixed', 'ages': [50, 60, 70]},
    'bestfixed_q10y_54_64_74': {'kind': 'fixed', 'ages': [54, 64, 74]},
    'dp_death_lam0.001561_q10y': dict(kind='policy',
                                      policy_male=os.path.join(POL, 'c6bhi_death_lam0.001561_sex1.npz'),
                                      policy_female=os.path.join(POL, 'c6bhi_death_lam0.001561_sex2.npz'),
                                      observed_class=False),
}
ADAPT = 'dp_death_lam0.001561_q10y'
# values first reported for the estimation-seed persons (deaths per 100,000: none, 10-yearly, best fixed,
# adaptive; adaptive colonoscopies per person), used by --check-old-seeds only
REPORTED_OLD_SEEDS = {
    'onset125': dict(deaths=(2181, 1129, 1071, 971), colos=2.349),
    'prog125': dict(deaths=(2263, 1209, 1130, 1025), colos=2.299),
    'det085': dict(deaths=(1885, 1120, 1066, 991), colos=2.252),
    'rp0.75': dict(deaths=(1968, 1035, 981, 934), colos=2.331),
    'rp0.5': dict(deaths=(2004, 1031, 976, 964), colos=2.351),
}


def ptag(tag, pert, old=False):
    return ('oldseed_check/' if old else '') + f'pert_{pert}/{tag}'


def compress_risk(risk, power, pool):
    """individual_risk ** power, rescaled so that the pool keeps its mean."""
    pool = np.asarray(pool, float)
    return np.asarray(risk, float) ** power * (pool.mean() / (pool ** power).mean())


def perturb_params(p, spec, pool):
    if 'new_polyp' in spec:
        p['new_polyp'] = np.asarray(p['new_polyp'], float) * spec['new_polyp']
    if 'age_progression' in spec:
        p['age_progression'] = np.asarray(p['age_progression'], float) * spec['age_progression']
    if 'colo_detection' in spec:
        sv = dict(p['stage_variables'])
        sv['Colo_Detection'] = np.minimum(np.asarray(sv['Colo_Detection'], float) * spec['colo_detection'], 1.0)
        p['stage_variables'] = sv
    if 'risk_power' in spec:
        p['individual_risk'] = compress_risk(p['individual_risk'], spec['risk_power'], pool)
    return p


def run_chunk_perturbed(job):
    """Worker entry point: engine_runner.run_chunk in the perturbed engine named
    by job['arm']['perturbation']."""
    for pth in (ROOT, CMOST_PY):
        if pth not in sys.path:
            sys.path.insert(0, pth)
    import engine_params as EP
    spec = PERTURBATIONS[job['arm']['perturbation']]
    orig = EP.prepare_simulation_params
    pool = np.asarray(EP.load_cmost13()['IndividualRisk'], float)

    def prepare(n):
        return perturb_params(orig(n), spec, pool)

    EP.prepare_simulation_params = prepare
    try:
        return run_chunk(job)
    finally:
        EP.prepare_simulation_params = orig


def jobs_for(perts, arms, n_total, old=False):
    n_chunks = n_total // 50_000
    seeds = estimation_chunk_seeds(n_chunks) if old else chunk_seeds(n_chunks)
    if not old:
        assert_eval_seeds_disjoint(seeds)
    jobs = []
    for pert in perts:
        for tag in arms:
            jobs += job_list(dict(ARMS[tag], perturbation=pert), ptag(tag, pert, old), n_total, 50_000, seeds=seeds)
    return jobs


def run(perts, arms, n_total, workers, old=False):
    jobs = jobs_for(perts, arms, n_total, old)
    todo = [j for j in jobs if not os.path.exists(j['out_path'])]
    print(f'[perturbed{" old-seed check" if old else ""}] {len(jobs) - len(todo)} cached, {len(todo)} to run, '
          f'workers={workers}', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_chunk_perturbed, j): j for j in todo}
        for i, f in enumerate(as_completed(futs)):
            f.result()
            print(f'  [{i + 1}/{len(todo)}] {os.path.relpath(futs[f]["out_path"], os.path.join(RES, "runs"))} '
                  f'({time.time() - t0:.0f}s)', flush=True)


def paths_of(tag, pert, n_total, old=False):
    return [j['out_path'] for j in jobs_for([pert], [tag], n_total, old)]


def per_chunk(d):
    dy = d['death_year'].astype(int)
    n = len(dy)
    return dict(death=(d['crc_death'] & (dy >= 40)).sum() / n * 1e5, dx=d['diagnosed'].sum() / n * 1e5,
                colos=d['n_policy_colo'].sum() / n, ly=np.maximum(dy - 1 - 40, 0).sum() / n * 1e3)


def paired(pa, pb):
    """Chunk-paired difference A - B (mean, SE over chunk pairs, t interval)."""
    A = [per_chunk(load_chunk(p)) for p in pa]
    B = [per_chunk(load_chunk(p)) for p in pb]
    out = {}
    for k in ('colos', 'death', 'dx', 'ly'):
        d = np.array([a[k] - b[k] for a, b in zip(A, B)])
        se = d.std(ddof=1) / np.sqrt(len(d))
        tc = stats.t.ppf(0.975, len(d) - 1)
        out[k] = dict(mean=float(d.mean()), se_chunk=float(se), n_chunks=len(d),
                      ci95_t=[float(d.mean() - tc * se), float(d.mean() + tc * se)])
    return out


def analyse(n_total, perts):
    out = dict(n=n_total, seeds='evaluation (engine_runner.BASE_SEED + 1000 i)', engines={})
    for pert in perts:
        P = {t: paths_of(t, pert, n_total) for t in ARMS}
        missing = [t for t in ARMS if not all(os.path.exists(p) for p in P[t])]
        if missing:
            print(f'  {pert}: missing chunks for {missing}, skipped'); continue
        s0 = load_chunk(P['none'][0]); sA = load_chunk(P[ADAPT][0])
        assert np.array_equal(s0['risk'], sA['risk'])
        base = aggregate(P['none'])
        arms = {}
        for t in ARMS:
            r = aggregate(P[t])
            if t != 'none':
                r.update(efficiency(r, base))
            arms[t] = r
        fb = [load_chunk(p)['summary'].get('hook_counters', {}) for p in P[ADAPT]]
        counters = {k: int(sum(c.get(k, 0) for c in fb)) for k in set().union(*[set(c) for c in fb])} if fb else {}
        out['engines'][pert] = dict(
            label=PERTURBATIONS[pert]['label'], arms=arms,
            contrasts={f'{ADAPT} - {ref}': paired(P[ADAPT], P[ref])
                       for ref in ('q10y', 'bestfixed_q10y_54_64_74', 'none')},
            hook_counters=counters)
    path = os.path.join(RES, f'eval_perturbed_n{n_total}.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    L = [f'# Perturbed engines: unchanged headline policy and CMOST13-chosen fixed comparators (n = {n_total:,} per arm)', '',
         'Evaluation seeds (disjoint from the estimation cohorts); mean +- SE over chunk pairs, per 100,000.', '',
         '| engine | deaths: none / 10-yearly / best fixed / adaptive | colos: 10-yearly / best fixed / adaptive | '
         'adaptive - 10-yearly (deaths) | adaptive - best fixed (deaths) | adaptive - best fixed (colos) |',
         '|---|---|---|---|---|---|']
    for pert, e in out['engines'].items():
        a = e['arms']; c = e['contrasts']
        d10 = c[f'{ADAPT} - q10y']; dbf = c[f'{ADAPT} - bestfixed_q10y_54_64_74']
        L.append(f"| {e['label']} | " + ' / '.join(f"{a[t]['crc_death_per_100k']:.1f}" for t in ARMS) + ' | '
                 + ' / '.join(f"{a[t]['colos_per_person']:.3f}" for t in list(ARMS)[1:]) + ' | '
                 f"{d10['death']['mean']:+.1f} +- {d10['death']['se_chunk']:.1f} | "
                 f"{dbf['death']['mean']:+.1f} +- {dbf['death']['se_chunk']:.1f} | {dbf['colos']['mean']:+.3f} |")
    md = path.replace('.json', '.md')
    with open(md, 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L)); print('saved', path, md)
    return out


def check_old_seeds(n_total, perts, arms):
    """Compare the old-seed re-run with the values first reported."""
    ok = True
    for pert in perts:
        rep = REPORTED_OLD_SEEDS[pert]
        for i, t in enumerate(ARMS):
            if t not in arms:
                continue
            P = paths_of(t, pert, n_total, old=True)
            if not all(os.path.exists(p) for p in P):
                print(f'  {pert} {t}: not run'); continue
            r = aggregate(P)
            line = f"  {pert:9s} {t:28s} deaths {r['crc_death_per_100k']:8.1f} (reported {rep['deaths'][i]})"
            good = round(r['crc_death_per_100k']) == rep['deaths'][i]
            if t == ADAPT:
                line += f"  colos {r['colos_per_person']:.3f} (reported {rep['colos']})"
                good = good and abs(r['colos_per_person'] - rep['colos']) < 0.0006
            print(line + ('  OK' if good else '  MISMATCH'))
            ok = ok and good
    print('old-seed check:', 'all reproduced' if ok else 'NOT reproduced')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--check-old-seeds', action='store_true',
                    help='run/compare on the estimation seeds to verify the implementation (not a result)')
    ap.add_argument('--perts', default=','.join(PERTURBATIONS))
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--n', type=int, default=1_000_000)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    perts = [p for p in a.perts.split(',') if p]
    arms = [t for t in a.arms.split(',') if t]
    if a.check_old_seeds:
        if a.run:
            run(perts, arms, a.n, a.workers, old=True)
        check_old_seeds(a.n, perts, arms)
        return
    if a.run:
        run(perts, arms, a.n, a.workers)
    if a.analyse:
        analyse(a.n, perts)


if __name__ == '__main__':
    main()
