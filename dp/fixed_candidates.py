"""Top in-model fixed schedules re-evaluated in the engine (Supplementary Table S24
and the Section 6.2 sentences that cite it).

The best fixed comparators of the paper (54/64/74 at the 10-yearly volume,
48/54/.../78 at the 5-yearly volume) were chosen IN THE MODEL, from the
exhaustive search of dp.fixed_search (results/dp/fixed_search_c6b.json,
2112 schedules, sexes pooled 50/50). Because in-model ranks of near-tied
schedules are unreliable, the runner-up schedules are also simulated in the
engine:

  group q10y : the TOP_K['q10y'] = 8 schedules with the lowest in-model CRC
               mortality among those whose in-model colonoscopy count does not
               exceed that of 10-yearly screening (50/60/70); compared with the
               headline adaptive policy dp_death_lam0.001561_q10y
  group q5y  : the TOP_K['q5y'] = 5 such schedules under the 5-yearly volume
               (50/55/.../75); compared with dp_death_lam0.00069_q5y

Rank 1 of each group is the best fixed comparator used throughout the paper;
the script checks that it equals the pipeline's pick (dp.run_pipeline: lowest
in-model deaths in the volume windows [2.2, 2.75] / [4.5, 5.2]) and that the
whole selection reproduces the schedules, ranks and in-model values of
Supplementary Table S24 (EXPECTED_S24).

Every arm runs on the evaluation seeds (engine_runner.BASE_SEED + 1000 i),
which no estimation cohort uses. Candidates that are standard arms keep their
standard tags (q10y, q5y, bestfixed_q10y_54_64_74,
bestfixed_q5y_48_54_60_66_72_78); the others are run under
results/dp/runs/fixedcand_<ages joined by _>. The adaptive arms and the
guideline arms are produced by the disjoint-persons queues; --run runs only
the new candidates unless --include-standard is given.

--check-old-seeds re-runs candidate arms on the seeds of the estimation
cohorts (results/dp/runs/oldseed_check/...) for one purpose only: to confirm
that this implementation reproduces the engine values first reported in
Table S24 (run with other code, on those seeds). Nothing from that directory
enters a result file.

python -m dp.fixed_candidates --select
python -m dp.fixed_candidates --run --n 1000000 --workers 6
python -m dp.fixed_candidates --analyse --n 1000000
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .common import RES, RUNS
from .engine_runner import (run_chunk, job_list, load_chunk, aggregate, efficiency, estimation_chunk_seeds,
                            chunk_seeds, assert_eval_seeds_disjoint)
from .paired_tables import paired as paired_contrast

POL = os.path.join(RES, 'policies')
FIXED_SEARCH = os.path.join(RES, 'fixed_search_c6b.json')
TOP_K = {'q10y': 8, 'q5y': 5}
GUIDE_AGES = {'q10y': [50, 60, 70], 'q5y': [50, 55, 60, 65, 70, 75]}
PIPELINE_WINDOW = {'q10y': (2.2, 2.75), 'q5y': (4.5, 5.2)}      # dp/run_pipeline.py, bestfixed pick


def _policy_arm(lam_str):
    return dict(kind='policy',
                policy_male=os.path.join(POL, f'c6bhi_death_lam{lam_str}_sex1.npz'),
                policy_female=os.path.join(POL, f'c6bhi_death_lam{lam_str}_sex2.npz'),
                observed_class=False)


ADAPT = {'q10y': 'dp_death_lam0.001561_q10y', 'q5y': 'dp_death_lam0.00069_q5y'}
ADAPT_ARMS = {'dp_death_lam0.001561_q10y': _policy_arm('0.001561'),
              'dp_death_lam0.00069_q5y': _policy_arm('0.00069')}


def set_adaptive(grp, tag):
    """Override the adaptive comparator of a group. dp.run_pipeline picks the headline lambdas from the
    200k grid at run time and names the arm dp_death_lam<lam>_<refs>; if the disjoint-persons re-run
    picks a different lambda (or one lambda for both references, suffix _q10y_q5y), pass that tag here.
    The policy files are c6bhi_death_lam<lam>_sex{1,2}.npz (sweep.policy_path, tag c6bhi)."""
    import re
    m = re.match(r'^dp_death_lam([0-9.eE+-]+?)_(q10y|q5y|q10y_q5y)$', tag)
    if not m:
        raise SystemExit(f'adaptive tag {tag!r} is not of the form dp_death_lam<lam>_<q10y|q5y|q10y_q5y>')
    old = ADAPT[grp]
    if old != tag and old not in [v for g, v in ADAPT.items() if g != grp]:
        ADAPT_ARMS.pop(old, None)
    ADAPT[grp] = tag
    ADAPT_ARMS[tag] = _policy_arm(m.group(1))
STANDARD_FIXED_TAGS = {(50, 60, 70): 'q10y', (50, 55, 60, 65, 70, 75): 'q5y',
                       (54, 64, 74): 'bestfixed_q10y_54_64_74',
                       (48, 54, 60, 66, 72, 78): 'bestfixed_q5y_48_54_60_66_72_78'}

# Supplementary Table S24 as first reported (engine columns on the ESTIMATION seeds).
# (ages, in-model rank, in-model deaths/100k, engine colos/person, engine deaths/100k)
EXPECTED_S24 = {
    'q10y': [((54, 64, 74), 1, 961.8, 2.441, 980.9), ((54, 65, 76), 2, 963.6, 2.386, 963.4),
             ((54, 64, 76), 3, 963.7, 2.397, 964.7), ((54, 66, 76), 4, 966.2, 2.373, 964.1),
             ((54, 66, 74), 5, 966.4, 2.418, 997.2), ((58, 67, 76), 6, 969.3, 2.334, 973.3),
             ((58, 68, 76), 7, 969.5, 2.319, 976.4), ((58, 68, 78), 8, 970.7, 2.271, 960.7)],
    'q5y': [((48, 54, 60, 66, 72, 78), 1, 697.0, 4.879, 724.5), ((45, 52, 59, 66, 73, 80), 2, 698.3, 4.836, 687.6),
            ((50, 56, 62, 68, 74, 80), 3, 706.3, 4.721, 712.9), ((49, 55, 61, 67, 73, 79), 4, 710.6, 4.802, 724.3),
            ((47, 53, 59, 65, 71, 77), 5, 716.4, 4.952, 737.5)],
}
# adaptive comparators as first reported (engine, estimation seeds): colos/person, deaths/100k
EXPECTED_ADAPT_OLD = {'q10y': (2.289, 899.8), 'q5y': (4.586, 682.5)}


# ---------------------------------------------------------------------------
# in-model selection
# ---------------------------------------------------------------------------
def fixed_tag(ages):
    ages = tuple(int(a) for a in ages)
    return STANDARD_FIXED_TAGS.get(ages, 'fixedcand_' + '_'.join(str(a) for a in ages))


def select_candidates(path=FIXED_SEARCH, top_k=TOP_K):
    """Per group: the top_k schedules with the lowest in-model CRC deaths among
    those whose in-model colonoscopies do not exceed the guideline schedule's."""
    rows = json.load(open(path))['rows']
    out = {}
    for grp, gages in GUIDE_AGES.items():
        ref = next(r for r in rows if r['ages'] == gages)
        elig = sorted([r for r in rows if r['n'] > 0 and r['colos'] <= ref['colos']], key=lambda r: r['death'])
        lo, hi = PIPELINE_WINDOW[grp]
        pipe_best = min([r for r in rows if lo <= r['colos'] <= hi], key=lambda r: r['death'])
        cands = []
        for i, r in enumerate(elig[:top_k[grp]]):
            cands.append(dict(rank=i + 1, ages=[int(a) for a in r['ages']], tag=fixed_tag(r['ages']),
                              model_death_per_100k=r['death'] * 1e5, model_inc_per_100k=r['inc'] * 1e5,
                              model_colos=r['colos'], model_ly_from40=r['ly'],
                              model_comp_death_per_100k=r['comp'] * 1e5))
        out[grp] = dict(guideline=dict(ages=gages, tag=grp, model_death_per_100k=ref['death'] * 1e5,
                                       model_colos=ref['colos']),
                        n_searched=len(rows), n_eligible=len(elig),
                        rule='lowest in-model CRC deaths among schedules with in-model colonoscopies <= guideline',
                        pipeline_window=[lo, hi], pipeline_best_ages=[int(a) for a in pipe_best['ages']],
                        rank1_is_pipeline_best=cands[0]['ages'] == [int(a) for a in pipe_best['ages']],
                        candidates=cands)
    return out


def verify_selection(sel, verbose=True):
    """Compare the selection with the schedules, ranks and in-model deaths of Table S24."""
    ok = True
    for grp, exp in EXPECTED_S24.items():
        got = sel[grp]['candidates']
        good = len(got) == len(exp)
        for c, (ages, rank, mdeath, _, _) in zip(got, exp):
            g = tuple(c['ages']) == ages and c['rank'] == rank and round(c['model_death_per_100k'], 1) == mdeath
            good = good and g
            if verbose:
                print(f"  {grp} rank {c['rank']}: {'/'.join(map(str, c['ages'])):24s} in-model deaths "
                      f"{c['model_death_per_100k']:.1f} colos {c['model_colos']:.3f}  "
                      f"(S24: {'/'.join(map(str, ages))} {mdeath})  {'OK' if g else 'MISMATCH'}")
        good = good and sel[grp]['rank1_is_pipeline_best']
        ok = ok and good
    if verbose:
        print('selection vs Table S24:', 'reproduced' if ok else 'NOT reproduced')
    return ok


def candidate_arms(sel):
    arms = {}
    for grp in sel:
        for c in sel[grp]['candidates']:
            arms[c['tag']] = {'kind': 'fixed', 'ages': c['ages']}
    return arms


def all_arms(sel):
    arms = candidate_arms(sel)
    arms.update({g: {'kind': 'fixed', 'ages': a} for g, a in GUIDE_AGES.items()})
    arms.update(ADAPT_ARMS)
    return arms


# ---------------------------------------------------------------------------
# engine runs
# ---------------------------------------------------------------------------
def otag(tag, old=False):
    return ('oldseed_check/' if old else '') + tag


def jobs_for(arms, tags, n_total, chunk, old=False):
    n_chunks = int(np.ceil(n_total / chunk))
    if old:
        seeds = estimation_chunk_seeds(n_chunks)
    else:
        seeds = None                            # job_list default: the evaluation seeds
        assert_eval_seeds_disjoint(chunk_seeds(n_chunks))
    jobs = []
    for t in tags:
        jobs += job_list(arms[t], otag(t, old), n_total, chunk, seeds=seeds)
    return jobs


def paths_of(arms, tag, n_total, chunk, old=False):
    return [j['out_path'] for j in jobs_for(arms, [tag], n_total, chunk, old)]


def run(arms, tags, n_total, chunk, workers, old=False):
    jobs = jobs_for(arms, tags, n_total, chunk, old)
    todo = [j for j in jobs if not os.path.exists(j['out_path'])]
    nopol = sorted({p for j in todo if j['arm'].get('kind') == 'policy'
                    for p in (j['arm']['policy_male'], j['arm']['policy_female']) if not os.path.exists(p)})
    if nopol:
        raise SystemExit(f'policy files not solved yet: {nopol}')
    print(f'[fixed candidates{" old-seed check" if old else ""}] {len(tags)} arms, {len(jobs) - len(todo)} chunks '
          f'cached, {len(todo)} to run, workers={workers}', flush=True)
    if not todo:
        return
    t0 = time.time()
    if workers <= 1:
        for i, j in enumerate(todo):
            run_chunk(j)
            print(f'  [{i + 1}/{len(todo)}] {os.path.relpath(j["out_path"], RUNS)} ({time.time() - t0:.0f}s)',
                  flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_chunk, j): j for j in todo}
        for i, f in enumerate(as_completed(futs)):
            f.result()
            print(f'  [{i + 1}/{len(todo)}] {os.path.relpath(futs[f]["out_path"], RUNS)} ({time.time() - t0:.0f}s)',
                  flush=True)


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
def _load(paths):
    out = {}
    for p in paths:
        d = load_chunk(p)
        out[d['summary']['seed']] = d
    return out


def _contrast(A, B):
    return {k: paired_contrast(A, B, k) for k in ('colos', 'death', 'dx', 'ly')}


def _share(num_rows, den_rows):
    """Ratio of two chunk-paired mean differences (candidate - guideline) /
    (adaptive - guideline), with a delta-method SE over chunk pairs."""
    a = np.asarray(num_rows, float); b = np.asarray(den_rows, float)
    k = len(a)
    r = a.mean() / b.mean()
    if k < 2:
        return dict(share=float(r), se_delta=float('nan'))
    cov = np.cov(np.vstack([a, b]), ddof=1) / k
    var = (cov[0, 0] - 2 * r * cov[0, 1] + r * r * cov[1, 1]) / b.mean() ** 2
    return dict(share=float(r), share_pct=float(100 * r), se_delta=float(np.sqrt(max(var, 0.0))))


def _chunk_death_diffs(A, B):
    seeds = sorted(set(A) & set(B))
    f = lambda d: (d['crc_death'] & (d['death_year'].astype(int) >= 40)).sum() / len(d['death_year']) * 1e5
    return [f(A[s]) - f(B[s]) for s in seeds]


def analyse(n_total, chunk=50_000, out_dir=RES):
    sel = select_candidates()
    sel_ok = verify_selection(sel, verbose=False)
    arms = all_arms(sel)
    out = dict(n=n_total, chunk=chunk, seeds='evaluation (engine_runner.BASE_SEED + 1000 i)',
               fixed_search=os.path.relpath(FIXED_SEARCH, RES), selection_reproduces_table_s25=sel_ok,
               groups={})
    none_paths = paths_of({'none': {'kind': 'none'}}, 'none', n_total, chunk)
    base = aggregate(none_paths) if all(os.path.exists(p) for p in none_paths) else None
    L = [f'# Top in-model fixed schedules re-evaluated in the engine (Supplementary Table S24; n = {n_total:,} per arm)',
         '', 'Evaluation seeds (disjoint from the estimation cohorts); chunk-paired mean +- SE (ddof 1) over '
         f'{int(np.ceil(n_total / chunk))} chunk pairs. Deaths and diagnoses per 100,000, life-years per 1000 from 40.',
         f'Selection reproduces the schedules, ranks and in-model deaths of Table S24: {sel_ok}.', '']
    for grp in ('q10y', 'q5y'):
        g = sel[grp]
        ad, gd = ADAPT[grp], grp
        tags = [c['tag'] for c in g['candidates']]
        need = [ad, gd] + tags
        P = {t: paths_of(arms, t, n_total, chunk) for t in need}
        missing = [t for t in need if not all(os.path.exists(p) for p in P[t])]
        if missing:
            print(f'  {grp}: missing chunks for {missing}, group skipped')
            out['groups'][grp] = dict(missing=missing)
            continue
        D = {t: _load(P[t]) for t in need}
        s0 = min(D[gd])
        for t in need[1:]:
            assert np.array_equal(D[gd][s0]['risk'], D[t][s0]['risk']), t
        agg = {}
        for t in need:
            r = aggregate(P[t])
            if base is not None:
                r.update(efficiency(r, base))
            agg[t] = r
        adapt_vs_guide = _contrast(D[ad], D[gd])
        den = _chunk_death_diffs(D[ad], D[gd])
        rows = []
        for c in g['candidates']:
            t = c['tag']
            row = dict(c)
            row['engine'] = dict(colos_per_person=agg[t]['colos_per_person'], colos_se=agg[t]['colos_se'],
                                 crc_death_per_100k=agg[t]['crc_death_per_100k'], crc_death_se=agg[t]['crc_death_se'],
                                 incidence_per_100k=agg[t]['incidence_per_100k'], incidence_se=agg[t]['incidence_se'],
                                 life_years_from40=agg[t]['life_years_from40'],
                                 life_years_per_1000=agg[t]['life_years_from40'] * 1e3,
                                 life_years_se_per_1000=agg[t]['life_years_se'] * 1e3,
                                 comp_death_per_100k=agg[t]['comp_death_per_100k'])
            if base is not None:
                row['engine'].update({k: agg[t][k] for k in ('deaths_averted_per_1000_colos', 'lyg_per_1000',
                                                              'death_reduction_pct')})
            row['adaptive_minus_candidate'] = _contrast(D[ad], D[t])
            row['candidate_minus_guideline'] = _contrast(D[t], D[gd]) if t != gd else None
            row['share_of_adaptive_advantage_over_guideline'] = (
                _share(_chunk_death_diffs(D[t], D[gd]), den) if t != gd else None)
            rows.append(row)
        best = min(rows, key=lambda r: r['engine']['crc_death_per_100k'])
        for r in rows:
            r['engine_best'] = r is best
        rank1 = rows[0]
        dmeans = [r['adaptive_minus_candidate']['death']['mean'] for r in rows]
        out['groups'][grp] = dict(
            adaptive=dict(tag=ad, **{k: agg[ad][k] for k in ('colos_per_person', 'colos_se', 'crc_death_per_100k',
                                                               'crc_death_se', 'incidence_per_100k', 'incidence_se',
                                                               'life_years_from40', 'life_years_se')}),
            guideline=dict(g['guideline'], **{k: agg[gd][k] for k in ('colos_per_person', 'crc_death_per_100k',
                                                                        'crc_death_se', 'incidence_per_100k',
                                                                        'life_years_from40')}),
            selection=dict(rule=g['rule'], n_searched=g['n_searched'], n_eligible=g['n_eligible'],
                           pipeline_window=g['pipeline_window'], rank1_is_pipeline_best=g['rank1_is_pipeline_best']),
            candidates=rows,
            adaptive_minus_guideline=adapt_vs_guide,
            model_choice=dict(ages=rank1['ages'], tag=rank1['tag'], engine=rank1['engine'],
                              adaptive_minus_candidate=rank1['adaptive_minus_candidate']),
            engine_best=dict(ages=best['ages'], tag=best['tag'], in_model_rank=best['rank'], engine=best['engine'],
                             adaptive_minus_candidate=best['adaptive_minus_candidate']),
            # spread of engine deaths among the in-model near-ties (cf. Table 4 note "about 20 deaths")
            engine_death_range_over_candidates=[float(min(r['engine']['crc_death_per_100k'] for r in rows)),
                                                float(max(r['engine']['crc_death_per_100k'] for r in rows))],
            adaptive_minus_candidate_death_min=float(min(dmeans)),
            adaptive_minus_candidate_death_max=float(max(dmeans)),
            adaptive_fewer_deaths_than_every_candidate_range=[float(-max(dmeans)), float(-min(dmeans))],
            engine_best_minus_model_choice=(_contrast(D[best['tag']], D[rank1['tag']])
                                            if best['tag'] != rank1['tag'] else None),
            # "Re-optimising fixed ages captured X% of the adaptive policy's advantage over the guideline":
            # (candidate - guideline) / (adaptive - guideline), chunk-paired death means
            share_captured=dict(
                definition='(candidate - guideline) / (adaptive - guideline), CRC deaths per 100k, chunk-paired means',
                adaptive_minus_guideline_death=adapt_vs_guide['death'],
                model_choice=dict(ages=rank1['ages'], candidate_minus_guideline_death=rank1['candidate_minus_guideline']['death'],
                                  **rank1['share_of_adaptive_advantage_over_guideline']),
                engine_best=dict(ages=best['ages'], candidate_minus_guideline_death=best['candidate_minus_guideline']['death'],
                                 **best['share_of_adaptive_advantage_over_guideline'])),
        )
        G = out['groups'][grp]
        a = G['adaptive']
        L += [f"## {'10-yearly' if grp == 'q10y' else '5-yearly'} volume (adaptive {ad}: {a['colos_per_person']:.3f} "
              f"colonoscopies, {a['crc_death_per_100k']:.1f} deaths; guideline {'/'.join(map(str, GUIDE_AGES[grp]))}: "
              f"{G['guideline']['colos_per_person']:.3f}, {G['guideline']['crc_death_per_100k']:.1f})", '',
              '| in-model rank | ages | in-model deaths | in-model colos | engine colos | engine deaths (SE) | engine dx (SE) '
              '| engine LY/1000 | adaptive - fixed: d deaths | d colos | d dx | d LY/1000 | fixed - guideline: d deaths | d colos |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for r in rows:
            e, c, q = r['engine'], r['adaptive_minus_candidate'], r['candidate_minus_guideline']
            L.append(f"| {r['rank']}{' (engine-best)' if r['engine_best'] else ''} | {'/'.join(map(str, r['ages']))} | "
                     f"{r['model_death_per_100k']:.1f} | {r['model_colos']:.3f} | {e['colos_per_person']:.3f} | "
                     f"{e['crc_death_per_100k']:.1f} ({e['crc_death_se']:.1f}) | {e['incidence_per_100k']:.1f} "
                     f"({e['incidence_se']:.1f}) | {e['life_years_per_1000']:.1f} | "
                     f"{c['death']['mean']:+.1f} +- {c['death']['se_chunk']:.1f} | {c['colos']['mean']:+.3f} | "
                     f"{c['dx']['mean']:+.1f} +- {c['dx']['se_chunk']:.1f} | {c['ly']['mean']:+.1f} +- {c['ly']['se_chunk']:.1f} | "
                     + (f"{q['death']['mean']:+.1f} +- {q['death']['se_chunk']:.1f} | {q['colos']['mean']:+.3f} |"
                        if q else '0 | 0 |'))
        sc = G['share_captured']
        L += ['', f"Adaptive - every candidate (deaths): {G['adaptive_minus_candidate_death_min']:+.1f} to "
                  f"{G['adaptive_minus_candidate_death_max']:+.1f}; engine-best candidate "
                  f"{'/'.join(map(str, best['ages']))} (in-model rank {best['rank']}).",
              f"Adaptive - guideline (deaths): {adapt_vs_guide['death']['mean']:+.1f} +- "
              f"{adapt_vs_guide['death']['se_chunk']:.1f}.",
              f"Share captured by re-optimising fixed ages: model's choice "
              f"{sc['model_choice']['candidate_minus_guideline_death']['mean']:+.1f} +- "
              f"{sc['model_choice']['candidate_minus_guideline_death']['se_chunk']:.1f} of "
              f"{adapt_vs_guide['death']['mean']:+.1f} = {100 * sc['model_choice']['share']:.0f}%; engine-best "
              f"{sc['engine_best']['candidate_minus_guideline_death']['mean']:+.1f} +- "
              f"{sc['engine_best']['candidate_minus_guideline_death']['se_chunk']:.1f} = "
              f"{100 * sc['engine_best']['share']:.0f}%.", '']
    path = os.path.join(out_dir, f'eval_fixed_candidates_n{n_total}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, default=float)
    md = path.replace('.json', '.md')
    with open(md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L)); print('saved', path, md)
    return out


def check_old_seeds(arms, tags, n_total, chunk):
    """Compare old-seed re-runs with the engine values first reported in Table S24."""
    rep = {fixed_tag(e[0]): (e[3], e[4]) for grp in EXPECTED_S24 for e in EXPECTED_S24[grp]}
    rep.update({ADAPT[g]: v for g, v in EXPECTED_ADAPT_OLD.items()})
    ok = True
    for t in tags:
        if t not in rep:
            continue
        P = paths_of(arms, t, n_total, chunk, old=True)
        if not all(os.path.exists(p) for p in P):
            print(f'  {t}: not run'); continue
        r = aggregate(P)
        good = (abs(r['crc_death_per_100k'] - rep[t][1]) < 0.051 and abs(r['colos_per_person'] - rep[t][0]) < 0.0006)
        print(f"  {t:36s} colos {r['colos_per_person']:.3f} (reported {rep[t][0]})  deaths "
              f"{r['crc_death_per_100k']:.1f} (reported {rep[t][1]})  {'OK' if good else 'MISMATCH'}")
        ok = ok and good
    print('old-seed check:', 'all reproduced' if ok else 'NOT reproduced')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--select', action='store_true', help='print the in-model selection and verify it against Table S24')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--include-standard', action='store_true',
                    help='also run the standard arms (guidelines, model-best fixed, adaptive) if missing')
    ap.add_argument('--check-old-seeds', action='store_true',
                    help='run/compare on the estimation seeds to verify the implementation (not a result)')
    ap.add_argument('--arms', default='', help='comma-separated subset of arm tags to run')
    ap.add_argument('--n', type=int, default=1_000_000)
    ap.add_argument('--chunk', type=int, default=50_000)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--adapt-q10y', default=ADAPT['q10y'],
                    help='adaptive comparator tag of the 10-yearly group (as named by dp.run_pipeline headline)')
    ap.add_argument('--adapt-q5y', default=ADAPT['q5y'],
                    help='adaptive comparator tag of the 5-yearly group (as named by dp.run_pipeline headline)')
    a = ap.parse_args()
    set_adaptive('q10y', a.adapt_q10y)
    set_adaptive('q5y', a.adapt_q5y)
    sel = select_candidates()
    if a.select or not (a.run or a.analyse or a.check_old_seeds):
        verify_selection(sel)
    arms = all_arms(sel)
    std = set(STANDARD_FIXED_TAGS.values()) | set(ADAPT_ARMS)
    if a.arms:
        tags = [t for t in a.arms.split(',') if t]
        unknown = [t for t in tags if t not in arms]
        if unknown:
            raise SystemExit(f'unknown arms {unknown}; known: {sorted(arms)}')
    elif a.check_old_seeds:
        tags = list(candidate_arms(sel))                 # fixed candidates only (deterministic, policy-free)
    else:
        tags = [t for t in arms if a.include_standard or t not in std]
    if a.check_old_seeds:
        if a.run:
            run(arms, tags, a.n, a.chunk, a.workers, old=True)
        check_old_seeds(arms, tags, a.n, a.chunk)
        return
    if a.run:
        run(arms, tags, a.n, a.chunk, a.workers)
    if a.analyse:
        analyse(a.n, a.chunk)


if __name__ == '__main__':
    main()
