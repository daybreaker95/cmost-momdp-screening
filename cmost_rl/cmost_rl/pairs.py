"""Paired counterfactual advantages and the policy-improvement step.

For every clone z2 branched from original z at year yb with alternative
next-colonoscopy age ka (vs the policy's kg):

    G(x) = exit cost of x charged at/after yb  +  lam * colonoscopies of x at ages >= yb
    delta = G(z2) - G(z)                     (alternative minus policy)

Because z and z2 share their state at yb and all natural-history random
numbers afterwards (common random numbers), delta is zero for most pairs and
its variance is a small fraction of that of an unpaired return difference.

Improvement: per class c and alternative offset, the paired mean and its SE;
a class adopts the alternative with the most negative mean that is
significant (mean < -z * SE, n >= n_min).  Offsets are also pooled over the
age bands of a (sex, finding, history) group, so an alternative that helps
consistently across ages can be adopted even where a single band is thin.
"""
from __future__ import annotations

import numpy as np

from .common import AGE_MIN, AGE_MAX, DC_COMP
from .env import EpisodeBatch
from .exit_values import ExitValues
from .transitions import RewardSpec
from .smdp import (SMDPPolicy, NEVER, NEVER_AGE, START_CLASS, N_CLASSES, N_ALL_CLASSES, N_BANDS, class_name)

OFF_NEVER = 999          # offset code for "never"
OFF_FROM_NEVER = -999    # alternative when the policy's action is never: absolute k


def _cost_after(batch: EpisodeBatch, idx, yb, rs: RewardSpec, ev: ExitValues):
    """Objective of persons `idx` counted from year yb (per person)."""
    sex = batch['sex'].astype(int)[idx]; dxy = batch['dx_year'].astype(int)[idx]; dxs = batch['dx_stage'].astype(int)[idx]
    dc = batch['death_cause'].astype(int)[idx]
    act = batch['act']                                   # (N_AGES, n): -1 / 0 / 1
    yrs = np.arange(AGE_MIN, AGE_MAX + 1)[:, None]
    colos = ((act[:, idx] == 1) & (yrs >= yb[None, :])).sum(axis=0)
    cost = rs.lam * colos
    dx = (dxy > 0) & (dxy >= yb)
    cost = cost + dx * (rs.w_inc + rs.w_death * ev.p_death(sex, np.maximum(dxy, AGE_MIN), dxs))
    cost = cost + rs.w_comp * (dc == DC_COMP)
    return cost, colos, dx.astype(float)


def extract_pairs(batch: EpisodeBatch, rs: RewardSpec, ev: ExitValues):
    z2 = np.where(batch['is_clone'])[0]
    z = batch['clone_of'][z2].astype(int)
    yb = batch['b_year'][z2].astype(int)
    cls = batch['b_cls'][z2].astype(int)
    kg = batch['b_kg'][z2].astype(np.int64); ka = batch['b_ka'][z2].astype(np.int64)
    g2, c2, d2 = _cost_after(batch, z2, yb, rs, ev)
    g1, c1, d1 = _cost_after(batch, z, yb, rs, ev)
    # offset code of the INTENDED alternative relative to the policy's action code
    # (NEVER = 0): both finite -> kalt - kpol; alternative never -> OFF_NEVER;
    # policy never -> OFF_FROM_NEVER - kalt (absolute alternative)
    kpol = batch['b_kpol'][z2].astype(np.int64); kalt = batch['b_kalt'][z2].astype(np.int64)
    off = np.where((kpol != NEVER) & (kalt != NEVER), kalt - kpol,
                   np.where(kalt == NEVER, OFF_NEVER, OFF_FROM_NEVER - kalt)).astype(np.int64)
    return dict(cls=cls, off=off, delta=g2 - g1, dcolos=c2 - c1, ddx=d2 - d1, yb=yb, kg=kg, ka=ka)


def summarise(pairs, n_min=30):
    """Per (class, offset): n, mean delta, SE; plus pooled over age bands."""
    key = pairs['cls'].astype(np.int64) * 10_000 + (pairs['off'] + 5000)
    uk, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv).astype(float)
    s1 = np.bincount(inv, weights=pairs['delta']); s2 = np.bincount(inv, weights=pairs['delta'] ** 2)
    sc = np.bincount(inv, weights=pairs['dcolos'])
    mean = s1 / n
    var = np.maximum(s2 / n - mean ** 2, 0.0)
    se = np.sqrt(var / np.maximum(n - 1, 1))
    out = {}
    for k, c_off, nn, m, s, dc in zip(uk, uk, n, mean, se, sc / n):
        c = int(k // 10_000); off = int(k % 10_000) - 5000
        out[(c, off)] = dict(n=int(nn), mean=float(m), se=float(s), dcolos=float(dc))
    # pooled over age bands (interval classes only): group id = class // N_BANDS
    pooled = {}
    keyp = (pairs['cls'] // N_BANDS).astype(np.int64) * 10_000 + (pairs['off'] + 5000)
    mask = pairs['cls'] < START_CLASS
    uk, inv = np.unique(keyp[mask], return_inverse=True)
    n = np.bincount(inv).astype(float)
    d = pairs['delta'][mask]
    s1 = np.bincount(inv, weights=d); s2 = np.bincount(inv, weights=d ** 2)
    mean = s1 / n; var = np.maximum(s2 / n - mean ** 2, 0.0); se = np.sqrt(var / np.maximum(n - 1, 1))
    for k, nn, m, s in zip(uk, n, mean, se):
        pooled[(int(k // 10_000), int(k % 10_000) - 5000)] = dict(n=int(nn), mean=float(m), se=float(s))
    return out, pooled


def concat_pairs(list_of_pairs):
    keys = list_of_pairs[0].keys()
    return {k: np.concatenate([p[k] for p in list_of_pairs]) for k in keys}


def filter_current(pairs, policy: SMDPPolicy):
    """Keep only the pairs whose recorded policy action (kg, absolute age) is
    consistent with the CURRENT policy's action for that class: kg == NEVER_AGE
    iff the class is never, and for interval classes yb - kg... (the decision
    year is not stored) -> we compare the recorded offset structure only:
    pairs collected while the class had a different k are dropped via the
    'k_at' array stored by the trainer."""
    if 'k_at' not in pairs:
        return pairs
    keep = np.array([policy.k_of_class(int(c)) == int(k) for c, k in zip(pairs['cls'], pairs['k_at'])])
    return {k: v[keep] for k, v in pairs.items()}


def improve(policy: SMDPPolicy, pairs, z_thresh=2.0, n_min=30, verbose=True):
    """One policy-improvement step. Returns (new_policy, changes, est_gain)
    where est_gain = sum over changed classes of (n_pairs-weighted) mean gain
    per branched person (a rough predictor of the next iteration's change)."""
    per, pooled = summarise(pairs, n_min)
    new = policy.copy()
    changes = []
    occ = np.bincount(pairs['cls'], minlength=N_ALL_CLASSES).astype(float)
    occ /= max(occ.sum(), 1)

    def apply(c, off):
        k = policy.k_of_class(c)
        if off == OFF_NEVER:
            return NEVER
        if off <= OFF_FROM_NEVER:
            return -(off - OFF_FROM_NEVER)           # absolute alternative (start age or interval)
        if k == NEVER:
            return None
        nk = k + off
        if c >= START_CLASS:
            return nk if AGE_MIN <= nk <= AGE_MAX else None
        return nk if 1 <= nk <= 40 else None

    for c in range(N_ALL_CLASSES):
        best = None
        for (cc, off), st in per.items():
            if cc != c or st['n'] < n_min:
                continue
            if st['mean'] < -z_thresh * st['se'] and (best is None or st['mean'] < best[1]['mean']):
                best = (off, st, 'own')
        if best is None and c < START_CLASS:
            g = c // N_BANDS
            for (gg, off), st in pooled.items():
                if gg != g or st['n'] < n_min:
                    continue
                if st['mean'] < -z_thresh * st['se'] and (best is None or st['mean'] < best[1]['mean']):
                    best = (off, st, 'pooled')
        if best is None:
            continue
        off, st, src = best
        nk = apply(c, off)
        if nk is None or nk == policy.k_of_class(c):
            continue
        new.set_class(c, nk)
        changes.append(dict(cls=c, name=class_name(c), old=policy.k_of_class(c), new=nk, off=off, src=src, **st))
    est_gain = float(sum(ch['mean'] * occ[ch['cls']] for ch in changes))
    if verbose:
        for ch in changes:
            print(f"  change {ch['name']:55s} {ch['old']:>3} -> {ch['new']:>3}  delta {ch['mean']:+.5f} +- {ch['se']:.5f} "
                  f"(n={ch['n']}, {ch['src']})", flush=True)
    return new, changes, est_gain


def coverage_report(pairs, top=12):
    per, pooled = summarise(pairs)
    lines = [f'pairs: {len(pairs["delta"])}; classes with pairs: {len(np.unique(pairs["cls"]))}; '
             f'mean |delta| {np.abs(pairs["delta"]).mean():.5f}; fraction exactly zero {np.mean(pairs["delta"] == 0):.3f}']
    order = sorted(per.items(), key=lambda kv: kv[1]['mean'])[:top]
    for (c, off), st in order:
        lines.append(f"  {class_name(c):55s} off {off:>5} n {st['n']:6d} delta {st['mean']:+.5f} +- {st['se']:.5f}")
    return '\n'.join(lines)
