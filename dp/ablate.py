"""Model-structure ablation: how much does each modelling choice matter?

Re-estimates the kernels from the SAME cached engine cohorts under coarser
model structures and asks each variant to predict, as a cohort model, what
the engine does under no screening / 10-yearly / 5-yearly colonoscopy. The
variants differ only in the abstraction, never in the data:

  full          11 clinical states, (tau x last finding) memory, 6 risk classes
  pooled        polyp stages pooled to early/advanced (7 clinical states)
  nomem         no memory conditioning (one natural-history kernel per age)
  pooled_nomem  both coarsenings
  c1 / c3       1 or 3 latent risk classes instead of 6

python -m dp.ablate --out results/dp/ablation.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

from . import estimate_kernels as EK
from .common import (
    RES, RUNS, NX, MAP18_TO_EXIT, DEFAULT_CLASS_CUTS, risk_thresholds, load_settings_pool,
)
from .model import ReducedPOMDP, evaluate_fixed

SCHEDULES = {'none': [], 'q10y': [50, 60, 70], 'q5y': [50, 55, 60, 65, 70, 75]}

# 18-state -> pooled 7-state clinical axis (N, EarlyAdenoma, AdvAdenoma, U I-IV)
MAP_POOLED = np.full(18, -1, dtype=np.int8)
MAP_POOLED[0] = 0
for s in (1, 2, 3, 4):
    MAP_POOLED[s] = 1
for s in (5, 6):
    MAP_POOLED[s] = 2
for k, s in enumerate((7, 8, 9, 10)):
    MAP_POOLED[s] = 3 + k

VARIANTS = {
    'full':         dict(pool=False, memory=True,  cuts=(0.5, 0.8, 0.95, 0.965, 0.98)),
    'pooled':       dict(pool=True,  memory=True,  cuts=(0.5, 0.8, 0.95, 0.965, 0.98)),
    'nomem':        dict(pool=False, memory=False, cuts=(0.5, 0.8, 0.95, 0.965, 0.98)),
    'pooled_nomem': dict(pool=True,  memory=False, cuts=(0.5, 0.8, 0.95, 0.965, 0.98)),
    'c1':           dict(pool=False, memory=True,  cuts=()),
    'c3':           dict(pool=False, memory=True,  cuts=(0.5, 0.9)),
}


def _set_axis(pool: bool):
    """Point the estimator at a coarser (or the full) clinical axis."""
    nc = 7 if pool else 11
    mp = MAP_POOLED if pool else np.array(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1], dtype=np.int8)
    EK.NC = nc
    EK.MAP18_TO_CLIN = mp
    EK.NT_W = nc + NX
    EK.NT_K = EK.NO4 * nc + NX
    EK._TO_CODE = np.where(mp >= 0, mp, nc + MAP18_TO_EXIT).astype(np.int16)
    return nc


_TRUE_MEM_INDEX = EK.mem_index


def _set_memory(on: bool):
    if on:
        EK.mem_index = _TRUE_MEM_INDEX
    else:
        EK.mem_index = lambda tau, ol: np.zeros(np.shape(tau), dtype=np.int64)


def estimate_variant(name, nh_paths, sc_paths, force=False):
    cfg = VARIANTS[name]
    out = os.path.join(RES, f'kernels_abl_{name}.npz')
    if os.path.exists(out) and not force:
        print(f'  [{name}] cached', flush=True)
        return out
    t0 = time.time()
    nc = _set_axis(cfg['pool'])
    _set_memory(cfg['memory'])
    cuts = cfg['cuts']
    n_class = len(cuts) + 1
    thr = risk_thresholds(load_settings_pool(), cuts) if cuts else np.zeros(0)
    print(f'  [{name}] estimating: {nc} clinical states, memory={cfg["memory"]}, {n_class} classes', flush=True)
    W1, K1, occ40, dx1, n1 = EK.accumulate(nh_paths, thr, n_class, with_logs=False, verbose=False)
    W2, K2, _, dx2, n2 = EK.accumulate(sc_paths, thr, n_class, with_logs=True, verbose=False)
    W = W1 + W2; Kc = K1 + K2; dx = dx1 + dx2
    Tw, Ew, K, X, fw, fk = EK.finalize(W, Kc)
    b0 = occ40.reshape(2, n_class * nc).astype(float); b0 /= b0.sum(axis=1, keepdims=True)
    Vd, Vl = EK.smooth_dx(dx)
    np.savez_compressed(out, Tw=Tw, Ew=Ew, K=K, X=X, b0=b0, thr=thr, cuts=np.array(cuts),
                        n_class=n_class, nc=nc, y0=EK.Y0, y1=EK.Y1, bands=np.array(EK.BANDS),
                        Vexit_death=Vd, Vexit_ly=Vl, n_nh=n1, n_screen=n2)
    print(f'  [{name}] saved ({time.time() - t0:.0f}s)', flush=True)
    return out


MASK_ARM = 'none_qr'          # quarterly-recorded no-screening arm on the evaluation seeds
N_REF = 1_000_000


def snapshot_masks(n_total=N_REF, mask_arm=MASK_ARM):
    """{seed: bool mask} of persons alive and undiagnosed at the age-40 decision
    epoch (start of the second quarter of age 40, quarterly-recorder row 157),
    read chunk by chunk from the quarterly-recorded no-screening arm on the
    default evaluation seeds. Raises if any chunk is missing. Also returns the
    'risk' and 'death_year' arrays used to check person-by-person identity."""
    from .common import MAP18_TO_CLIN
    from .engine_runner import job_list
    paths = [j['out_path'] for j in job_list({}, mask_arm, n_total, 50_000)]
    miss = [p for p in paths if not os.path.exists(p)]
    if miss:
        raise FileNotFoundError(f'{len(miss)}/{len(paths)} chunk files of the quarterly-recorded arm '
                                f"'{mask_arm}' are missing (first: {miss[0]}); run it with quarterly=True first")
    masks, ident = {}, {}
    for p in paths:
        z = np.load(p, allow_pickle=True)
        if 'qr' not in z.files:
            raise ValueError(f'{p} has no quarterly recording (qr)')
        seed = json.loads(str(z['summary']))['seed']
        masks[seed] = MAP18_TO_CLIN[z['qr'][157]] >= 0
        ident[seed] = (z['risk'], z['death_year'])
    return masks, ident


def engine_reference(n_total=N_REF):
    """Engine outcomes on the model's own population -- persons alive and
    undiagnosed at the age-40 decision epoch (the start of the second quarter
    of age 40, the snapshot from which the initial belief is estimated) -- per
    100 000, on the default evaluation seeds. The mask is read from the
    quarterly-recorded no-screening arm 'none_qr' (same seeds and persons as
    'none'; no policy colonoscopy precedes age 50 in any arm used here), so it
    transfers person by person; identity is asserted (equal 'risk' in every
    arm, and equal 'death_year' in the no-screening arm). No fallback: a
    missing chunk is an error."""
    from .engine_runner import job_list
    masks, ident = snapshot_masks(n_total)
    ref = {}
    for nm, tag in (('none', 'none'), ('q10y', 'q10y'), ('q5y', 'q5y')):
        paths = [j['out_path'] for j in job_list({}, tag, n_total, 50_000)]
        miss = [p for p in paths if not os.path.exists(p)]
        if miss:
            raise FileNotFoundError(f"{len(miss)}/{len(paths)} chunk files of arm '{tag}' are missing (first: {miss[0]})")
        N = D = I = C = 0
        for p in paths:
            d = np.load(p, allow_pickle=True)
            seed = json.loads(str(d['summary']))['seed']
            m = masks[seed]
            assert np.array_equal(d['risk'], ident[seed][0]), f'{tag} seed {seed}: persons differ from {MASK_ARM}'
            if tag == 'none':
                assert np.array_equal(d['death_year'], ident[seed][1]), f'none seed {seed}: outcomes differ from {MASK_ARM}'
            N += m.sum(); D += d['crc_death'][m].sum(); I += d['diagnosed'][m].sum()
            C += d['n_policy_colo'][m].sum()
        ref[nm] = dict(death=D / N * 1e5, inc=I / N * 1e5, colos=C / N, n=int(N), n_total=int(n_total),
                       mask=f"alive and undiagnosed at the age-40 decision snapshot (quarterly arm '{MASK_ARM}', "
                            'evaluation seeds)')
    for nm in ('q10y', 'q5y'):
        ref[nm]['death_reduction_pct'] = 100 * (1 - ref[nm]['death'] / ref['none']['death'])
        ref[nm]['inc_reduction_pct'] = 100 * (1 - ref[nm]['inc'] / ref['none']['inc'])
    return ref


def predict(kernels, frac_female=0.5):
    m = {s: ReducedPOMDP(s, kernels) for s in (1, 2)}
    out = {}
    for nm, ages in SCHEDULES.items():
        r = [evaluate_fixed(m[s], ages) for s in (1, 2)]
        out[nm] = {k: (1 - frac_female) * r[0][k] + frac_female * r[1][k] for k in r[0]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='*', default=list(VARIANTS))
    ap.add_argument('--out', default=os.path.join(RES, 'ablation.json'))
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--engine-only', action='store_true',
                    help='recompute only the engine reference (evaluation seeds) and replace it in the '
                         'existing --out json, keeping its in-model variant predictions; never re-estimates')
    a = ap.parse_args()
    if a.engine_only:
        prev = json.load(open(a.out))
        prev['engine'] = engine_reference()
        with open(a.out, 'w') as f:
            json.dump(prev, f, indent=1, default=float)
        print('engine reference: ' + ', '.join(f"{k} {v['death']:.1f}/{v['inc']:.1f} (n={v['n']:,})"
                                                for k, v in prev['engine'].items()))
        print('saved', a.out)
        return
    # estimation cohorts (other seeds; never evaluation persons)
    nh = sorted(glob.glob(os.path.join(RUNS, 'nh_quarterly', '*.npz')))
    sc = sorted(sum((glob.glob(os.path.join(RUNS, d, '*.npz'))
                     for d in ('screen_random_q', 'screen_random_q2')), []))
    print(f'cohorts: {len(nh)} never-screened chunks, {len(sc)} screened chunks', flush=True)
    need = [v for v in a.variants if a.force or not os.path.exists(os.path.join(RES, f'kernels_abl_{v}.npz'))]
    if need and (not nh or not sc):
        raise SystemExit(f'variants {need} need (re-)estimation but the estimation cohorts are missing '
                         '(results/dp/runs/nh_quarterly, screen_random_q*); refusing to estimate from nothing')
    ref = engine_reference()
    print(f"engine reference (n={ref['none']['n']:,}): " +
          ', '.join(f"{k} {v['death']:.0f}/{v['inc']:.0f}" for k, v in ref.items()), flush=True)
    rows = {}
    for name in a.variants:
        kern = estimate_variant(name, nh, sc, force=a.force)
        pr = predict(kern)
        rows[name] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in pr.items()}
    # report
    hdr = f"{'variant':14s}" + ''.join(f"{s + ' death':>14s}{s + ' inc':>13s}" for s in SCHEDULES)
    print('\n' + hdr)
    print(f"{'ENGINE':14s}" + ''.join(f"{ref[s]['death']:14.0f}{ref[s]['inc']:13.0f}" for s in SCHEDULES))
    for name, pr in rows.items():
        line = f'{name:14s}'
        for s in SCHEDULES:
            line += f"{pr[s]['death'] * 1e5:9.0f}({100 * (pr[s]['death'] * 1e5 / ref[s]['death'] - 1):+4.0f}%)"
            line += f"{pr[s]['inc'] * 1e5:8.0f}({100 * (pr[s]['inc'] * 1e5 / ref[s]['inc'] - 1):+4.0f}%)"
        print(line)
    print(f"\n{'variant':14s} {'q10y death red.':>16s} {'q10y inc red.':>14s} {'q5y death red.':>15s} {'q5y inc red.':>13s}")
    er = {s: (100 * (1 - ref[s]['death'] / ref['none']['death']), 100 * (1 - ref[s]['inc'] / ref['none']['inc']))
          for s in ('q10y', 'q5y')}
    print(f"{'ENGINE':14s} {er['q10y'][0]:15.1f}% {er['q10y'][1]:13.1f}% {er['q5y'][0]:14.1f}% {er['q5y'][1]:12.1f}%")
    for name, pr in rows.items():
        r = {s: (100 * (1 - pr[s]['death'] / pr['none']['death']), 100 * (1 - pr[s]['inc'] / pr['none']['inc']))
             for s in ('q10y', 'q5y')}
        print(f"{name:14s} {r['q10y'][0]:15.1f}% {r['q10y'][1]:13.1f}% {r['q5y'][0]:14.1f}% {r['q5y'][1]:12.1f}%")
    with open(a.out, 'w') as f:
        json.dump(dict(engine=ref, variants=rows), f, indent=1, default=float)
    print('\nsaved', a.out)


if __name__ == '__main__':
    main()
