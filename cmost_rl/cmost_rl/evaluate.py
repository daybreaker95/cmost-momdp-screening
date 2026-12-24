"""Engine evaluation utilities: arm tables, the lambda frontier and
matched-volume comparisons against fixed schedules.

All arms are simulated on the same evaluation chunk seeds (env.BASE_SEED_EVAL)
so every contrast is population-paired.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import env
from .common import RESULTS


def arm_table(tags, n, chunk=25_000, base_tag='none'):
    """dict tag -> aggregate metrics (+ efficiency vs base_tag)."""
    base = env.aggregate(env.load_arm(base_tag, n, chunk))
    out = {base_tag: base}
    for t in tags:
        if t == base_tag:
            continue
        r = env.aggregate(env.load_arm(t, n, chunk))
        r.update(env.efficiency(r, base))
        out[t] = r
    return out


def paired_contrasts(tag_a, tag_b, n, chunk=25_000):
    a, b = env.load_arm(tag_a, n, chunk), env.load_arm(tag_b, n, chunk)
    return {k: env.paired_diff(a, b, k) for k in ('crc_death', 'diagnosed', 'policy_colos')}


def interpolate_frontier(points, volume, key):
    """Linear interpolation of `key` on the (colos -> key) frontier at `volume`.
    points: list of dicts with colos_per_person and key."""
    pts = sorted(points, key=lambda p: p['colos_per_person'])
    xs = np.array([p['colos_per_person'] for p in pts]); ys = np.array([p[key] for p in pts])
    if volume < xs.min() or volume > xs.max():
        return float('nan')
    return float(np.interp(volume, xs, ys))


def matched_volume_table(policy_points, comparators, base):
    """For each comparator arm, the frontier value at the comparator's volume."""
    rows = []
    for name, r in comparators.items():
        vol = r['colos_per_person']
        d = interpolate_frontier(policy_points, vol, 'crc_death_per_100k')
        i = interpolate_frontier(policy_points, vol, 'incidence_per_100k')
        rows.append(dict(comparator=name, volume=vol,
                         comp_deaths=r['crc_death_per_100k'], policy_deaths=d,
                         death_gain_pct=100 * (r['crc_death_per_100k'] - d) / r['crc_death_per_100k'] if d == d else float('nan'),
                         comp_dx=r['incidence_per_100k'], policy_dx=i,
                         dx_gain_pct=100 * (r['incidence_per_100k'] - i) / r['incidence_per_100k'] if i == i else float('nan'),
                         comp_deaths_averted_per_1000c=r.get('deaths_averted_per_1000_colos', float('nan')),
                         policy_deaths_averted_per_1000c=((base['crc_death_per_100k'] - d) / 1e5 * 1e3 / vol) if d == d else float('nan'),
                         comp_dx_averted_per_1000c=r.get('cases_averted_per_1000_colos', float('nan')),
                         policy_dx_averted_per_1000c=((base['incidence_per_100k'] - i) / 1e5 * 1e3 / vol) if i == i else float('nan')))
    return rows


def md_table(rows, cols, fmt=None):
    fmt = fmt or {}
    head = '| ' + ' | '.join(cols) + ' |\n|' + '|'.join('---' for _ in cols) + '|\n'
    body = ''
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, '')
            if isinstance(v, float):
                cells.append(fmt.get(c, '{:.3f}').format(v))
            else:
                cells.append(str(v))
        body += '| ' + ' | '.join(cells) + ' |\n'
    return head + body
