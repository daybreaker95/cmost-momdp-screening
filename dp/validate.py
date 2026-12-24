"""Model-vs-engine validation: exact in-model predictions for no-screening /
q10y / q5y against paired real-engine runs, decision-time occupancy
trajectories from quarterly recordings, and the curves of manuscript Figure 2.

Engine arms are read on the default EVALUATION seeds
(dp.engine_runner.job_list, seeds=None), never by globbing a directory; every
chunk must exist. Quarterly-recorded arms are processed chunk by chunk (each
chunk holds a (400, 50000) int8 array), so memory stays at one chunk.

python -m dp.validate --kernels results/dp/kernels_c6b.npz --runs-none none_qr --runs-q10y q10y_qr --runs-q5y q5y_qr

Output (results/dp/validation.json unless --out):
  model            in-model predictions (whole age-40 cohort of the model)
  engine           engine aggregate over ALL persons of each arm (dp.engine_runner.aggregate)
  engine_snapshot  engine outcomes among persons alive and undiagnosed at the
                   age-40 decision snapshot (quarterly row 157), per 100,000,
                   and the model's relative error against them (Table 1A)
  occupancy        {<arm>_sex<s>: {engine, model}}: (60, NC + 1) decision-time
                   occupancy fractions of the age-40 cohort, ages 40-99
                   (clinical states 0..10, last column exited)
  figure2          Figure 2 panels, in percent of the age-40 cohort:
                   {ages, A: {arm, sex, title, engine: {early_adenoma,
                   advanced_adenoma, undetected_crc}, model: {...}}, B: {...}}
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .common import RES, NC, MAP18_TO_CLIN, WAIT, SCREEN
from .model import ReducedPOMDP, evaluate_fixed
from .engine_runner import aggregate, job_list

SCHEDULES = {'none': [], 'q10y': [50, 60, 70], 'q5y': [50, 55, 60, 65, 70, 75]}
AGES = range(40, 100)
SNAPSHOT_ROW = 157                     # quarterly row of the age-40 decision epoch (start of Q2 of age 40)
FIG2_STATES = (('early_adenoma', slice(1, 5)), ('advanced_adenoma', slice(5, 7)), ('undetected_crc', slice(7, 11)))
FIG2_PANELS = (('A', 'q10y', 1, '10-yearly screening (50/60/70), men'), ('B', 'none', 1, 'No screening, men'))


def model_predictions(kernels, frac_female=0.5):
    models = {s: ReducedPOMDP(s, kernels) for s in (1, 2)}
    out = {}
    for name, ages in SCHEDULES.items():
        r1 = evaluate_fixed(models[1], ages); r2 = evaluate_fixed(models[2], ages)
        out[name] = {k: (1 - frac_female) * r1[k] + frac_female * r2[k] for k in r1}
    return out, models


def arm_paths(run_dir, n_total=1_000_000):
    """Chunk files of an engine arm on the default evaluation seeds (job_list
    order). Raises if any is missing."""
    paths = [j['out_path'] for j in job_list({}, run_dir, n_total, 50_000)]
    miss = [p for p in paths if not os.path.exists(p)]
    if miss:
        raise FileNotFoundError(f"arm '{run_dir}': {len(miss)}/{len(paths)} chunk files missing on the "
                                f'evaluation seeds (first: {miss[0]})')
    return paths


def engine_summary(run_dir, n_total=1_000_000):
    return aggregate(arm_paths(run_dir, n_total))


def engine_quarterly(run_dir, n_total=1_000_000, ages=AGES):
    """One chunk-by-chunk pass over a quarterly-recorded arm.

    Returns (occ, snap): occ = {sex: (len(ages), NC + 1) decision-time
    clinical occupancy among persons alive and undiagnosed at the age-40
    decision, as fractions of that cohort (last column exited)}, or None if the
    arm has no quarterly recording; snap = outcomes of that cohort (n, CRC
    deaths and diagnoses per 100,000, policy colonoscopies per person)."""
    occ = {1: np.zeros((len(ages), NC + 1)), 2: np.zeros((len(ages), NC + 1))}
    N = D = X = C = 0
    has_qr = None
    for p in arm_paths(run_dir, n_total):
        d = np.load(p, allow_pickle=True)
        if 'qr' not in d.files:
            if has_qr:
                raise ValueError(f'{p}: no quarterly recording although other chunks have one')
            has_qr = False
            continue
        if has_qr is False:
            raise ValueError(f'{p}: quarterly recording present in some chunks only')
        has_qr = True
        qr = d['qr']; sex = d['sex']
        ok = MAP18_TO_CLIN[qr[SNAPSHOT_ROW]] >= 0
        dy = d['death_year'].astype(int)
        N += ok.sum(); D += (d['crc_death'] & (dy >= 40))[ok].sum(); X += d['diagnosed'][ok].sum()
        C += d['n_policy_colo'][ok].sum()
        for sx in (1, 2):
            m = ok & (sex == sx)
            for i, y in enumerate(ages):
                s = MAP18_TO_CLIN[qr[(y - 1) * 4 + 1][m]]
                occ[sx][i, :NC] += np.bincount(s[s >= 0], minlength=NC)
                occ[sx][i, NC] += (s < 0).sum()
        del qr, d
    if not has_qr:
        return None, None
    for sx in occ:
        tot = occ[sx].sum(axis=1, keepdims=True)
        occ[sx] = np.where(tot > 0, occ[sx] / np.maximum(tot, 1), np.nan)
    snap = dict(n=int(N), death=float(D / N * 1e5), dx=float(X / N * 1e5), colos=float(C / N))
    return occ, snap


def occupancy_engine(run_dir, ages=AGES, n_total=1_000_000):
    """Decision-time (start of Q2) clinical occupancy among persons alive &
    undiagnosed at the age-40 decision, by sex: dict sex -> (len(ages), NC+1)."""
    occ, _ = engine_quarterly(run_dir, n_total, ages)
    if occ is None:
        return {1: np.full((len(ages), NC + 1), np.nan), 2: np.full((len(ages), NC + 1), np.nan)}
    return occ


def occupancy_model(model, schedule, ages=AGES):
    """Model decision-time occupancy (fraction of the age-40 cohort) per age,
    clinical marginal + exited mass, for a fixed schedule."""
    s = set(schedule)
    nodes = {model.initial_memory(): model.initial_belief().copy()}
    out = np.zeros((len(ages), NC + 1))
    for i, y in enumerate(ages):
        U = sum(nodes.values())
        out[i, :NC] = model.clinical_marginal(U)
        out[i, NC] = 1.0 - U.sum()
        a = SCREEN if (y in s and y <= model.age_max) else WAIT
        nxt = {}
        for (tau, ol), u in nodes.items():
            key = (y, tau, ol)
            for o, M in model.M[key][a].items():
                nk = model.succ[key][a][o]
                nxt[nk] = nxt.get(nk, 0) + u @ M
        nodes = nxt
    return out


def figure2_block(occupancy):
    """Figure 2 curves (percent of the age-40 cohort) from the occupancy dict."""
    out = dict(ages=list(AGES), note='Prevalence among persons alive and undiagnosed at the age-40 decision, '
                                     'percent of that cohort at each decision epoch (start of Q2 of each age); '
                                     'engine = quarterly-recorded evaluation-seed arm, model = MOMDP cohort propagation.')
    for letter, arm, sex, title in FIG2_PANELS:
        key = f'{arm}_sex{sex}'
        if key not in occupancy:
            continue
        panel = dict(arm=arm, sex=sex, occupancy_key=key, title=title)
        for src in ('engine', 'model'):
            a = np.asarray(occupancy[key][src], float)
            panel[src] = {nm: (a[:, sl].sum(axis=1) * 100).tolist() for nm, sl in FIG2_STATES}
        out[letter] = panel
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kernels', required=True)
    ap.add_argument('--runs-none', default='none_qr')
    ap.add_argument('--runs-q10y', default=None)
    ap.add_argument('--runs-q5y', default=None)
    ap.add_argument('--n', type=int, default=1_000_000, help='persons per engine arm (50,000-person chunks)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    pred, models = model_predictions(a.kernels)
    report = {'model': pred, 'engine': {}, 'engine_snapshot': {}, 'runs': {},
              'seeds': 'evaluation (engine_runner.BASE_SEED + 1000 i)', 'n': a.n}
    occ_e = {}
    for name, rd in (('none', a.runs_none), ('q10y', a.runs_q10y), ('q5y', a.runs_q5y)):
        if not rd:
            continue
        report['runs'][name] = rd
        report['engine'][name] = engine_summary(rd, a.n)
        occ, snap = engine_quarterly(rd, a.n)
        if snap is not None:
            p = pred[name]
            snap.update(model_death=p['death'] * 1e5, model_dx=p['inc'] * 1e5, model_colos=p['colos'],
                        rel_error_death_pct=100 * (p['death'] * 1e5 / snap['death'] - 1),
                        rel_error_dx_pct=100 * (p['inc'] * 1e5 / snap['dx'] - 1))
            report['engine_snapshot'][name] = snap
            occ_e[name] = occ
    if 'none' in report['engine_snapshot']:
        b = report['engine_snapshot']['none']
        for name in ('q10y', 'q5y'):
            s = report['engine_snapshot'].get(name)
            if s:
                s['engine_death_reduction_pct'] = 100 * (1 - s['death'] / b['death'])
                s['engine_dx_reduction_pct'] = 100 * (1 - s['dx'] / b['dx'])
                s['model_death_reduction_pct'] = 100 * (1 - pred[name]['death'] / pred['none']['death'])
                s['model_dx_reduction_pct'] = 100 * (1 - pred[name]['inc'] / pred['none']['inc'])
    print(f"{'arm':6s} {'':8s} {'death/100k':>10s} {'inc/100k':>9s} {'colos':>6s} {'LY':>6s}")
    for name in SCHEDULES:
        p = pred[name]
        print(f"{name:6s} {'model':8s} {p['death'] * 1e5:10.0f} {p['inc'] * 1e5:9.0f} {p['colos']:6.3f} {p['ly']:6.2f}")
        e = report['engine'].get(name)
        if e:
            print(f"{'':6s} {'engine':8s} {e['crc_death_per_100k']:10.0f} {e['incidence_per_100k']:9.0f} "
                  f"{e['policy_colos_per_person']:6.3f} {e['life_years_from40']:6.2f}   (n={e['n']:,}, all persons)")
        s = report['engine_snapshot'].get(name)
        if s:
            print(f"{'':6s} {'snapshot':8s} {s['death']:10.1f} {s['dx']:9.1f} {s['colos']:6.3f} {'':6s}   "
                  f"(n={s['n']:,} alive and undiagnosed at the age-40 decision; model error "
                  f"{s['rel_error_death_pct']:+.1f}% deaths, {s['rel_error_dx_pct']:+.1f}% dx)")
    for name in ('q10y', 'q5y', 'none'):
        if name not in occ_e:
            continue
        print(f'\n--- occupancy {name} (engine | model), % of age-40 cohort: N, P1-4, P5-6, U, exited')
        for sx in (1, 2):
            occ_m = occupancy_model(models[sx], SCHEDULES[name])
            for i, y in enumerate(AGES):
                if y in (41, 45, 49, 51, 53, 55, 58, 59, 61, 63, 65, 69, 71, 75, 79, 85, 90):
                    e = occ_e[name][sx][i] * 100; m = occ_m[i] * 100
                    f = lambda v: f'N {v[0]:5.1f} P1-4 {v[1:5].sum():5.1f} P5-6 {v[5:7].sum():5.2f} U {v[7:11].sum():5.2f} ex {v[11]:5.1f}'
                    print(f'sex{sx} y={y}: {f(e)} | {f(m)}')
            report.setdefault('occupancy', {})[f'{name}_sex{sx}'] = dict(engine=occ_e[name][sx].tolist(), model=occ_m.tolist())
    report['figure2'] = figure2_block(report.get('occupancy', {}))
    out = a.out or os.path.join(RES, 'validation.json')
    with open(out, 'w') as f:
        json.dump(report, f, default=float)
    print('saved', out)


if __name__ == '__main__':
    main()
