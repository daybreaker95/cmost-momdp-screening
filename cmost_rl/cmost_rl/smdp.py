"""Semi-Markov (interval) policy class and its local-search alternatives.

The screening programme decides, at every colonoscopy, WHEN the next
colonoscopy takes place -- and, at age AGE_MIN, when the first one does.
The decision state is the class

    (sex, finding at this colonoscopy, prior history, age band of this colonoscopy)

    finding      normal / adenoma (1-2) / multi (>= 3) / advanced   (this colonoscopy)
    prior hist   0 = no adenoma at any earlier colonoscopy
                 1 = earlier colonoscopies found adenomas (1-2) only
                 2 = an earlier colonoscopy found >= 3 adenomas or an advanced one
    age band     40-49 / 50-59 / 60-69 / 70-80

and the action is the interval k (years) to the next colonoscopy, or NEVER.
For the first colonoscopy the state is (sex) and the action the start age.

This is the natural granularity of clinical surveillance guidelines, and
coarse enough that every class receives thousands of paired counterfactual
roll-outs per training iteration (see pairs.py).
"""
from __future__ import annotations

import json

import numpy as np

from .common import AGE_MIN, AGE_MAX, N_FINDINGS, FINDING_NAMES, F_NORMAL, F_MULTI

NEVER = 0                     # interval / start-age code meaning "never"
NEVER_AGE = 10 ** 6
AGE_BANDS = [(40, 49), (50, 59), (60, 69), (70, 80)]
N_BANDS = len(AGE_BANDS)
N_HIST = 3
HIST_NAMES = ['no prior adenoma', 'prior adenoma', 'prior multi/advanced']
N_CLASSES = 2 * N_FINDINGS * N_HIST * N_BANDS
START_CLASS = N_CLASSES       # start-age classes: START_CLASS + (sex - 1)
N_ALL_CLASSES = N_CLASSES + 2


def band_of(age):
    age = np.asarray(age, int)
    b = np.zeros(age.shape, int)
    for i, (lo, hi) in enumerate(AGE_BANDS):
        b[(age >= lo) & (age <= hi)] = i
    return b


def hist_prior(n_pos_prior, worst_prior):
    """History level from the memory BEFORE the current colonoscopy."""
    n_pos_prior = np.asarray(n_pos_prior); worst_prior = np.asarray(worst_prior)
    return np.where(n_pos_prior == 0, 0, np.where(worst_prior >= F_MULTI, 2, 1))


def class_index(sex, finding, hist, band):
    return (((np.asarray(sex, int) - 1) * N_FINDINGS + np.asarray(finding, int)) * N_HIST
            + np.asarray(hist, int)) * N_BANDS + np.asarray(band, int)


def class_name(c):
    if c >= START_CLASS:
        return f"start age ({'male' if c == START_CLASS else 'female'})"
    b = c % N_BANDS; c //= N_BANDS
    h = c % N_HIST; c //= N_HIST
    f = c % N_FINDINGS; s = c // N_FINDINGS
    return f"{'M' if s == 0 else 'F'} {FINDING_NAMES[f]:7s} {HIST_NAMES[h]:20s} age {AGE_BANDS[b][0]}-{AGE_BANDS[b][1]}"


class SMDPPolicy:
    def __init__(self, first_age=None, interval=None):
        self.first_age = np.array([55, 55], int) if first_age is None else np.asarray(first_age, int).copy()
        self.interval = (np.full((2, N_FINDINGS, N_HIST, N_BANDS), 10, int) if interval is None
                         else np.asarray(interval, int).copy())

    def copy(self):
        return SMDPPolicy(self.first_age, self.interval)

    # -- decisions --------------------------------------------------------
    def start_age(self, sex):
        a = int(self.first_age[sex - 1])
        return NEVER_AGE if a == NEVER else a

    def next_age(self, sex, y, finding, hist):
        k = int(self.interval[sex - 1, finding, hist, band_of(y)])
        if k == NEVER or y + k > AGE_MAX:
            return NEVER_AGE
        return y + k

    def k_of_class(self, c):
        if c >= START_CLASS:
            return int(self.first_age[c - START_CLASS])
        return int(self.interval.ravel()[c])

    def set_class(self, c, k):
        if c >= START_CLASS:
            self.first_age[c - START_CLASS] = int(k)
        else:
            self.interval.ravel()[c] = int(k)

    # -- local-search alternatives ---------------------------------------
    @staticmethod
    def alternatives(c, k, step=None):
        """Candidate replacements for the current action k of class c.
        step=None: the full local neighbourhood; step=s: only k -+ s (two
        alternatives, so that every comparison receives many pairs)."""
        if step is not None:
            if k == NEVER:
                cand = [55, 65] if c >= START_CLASS else [5, 10]
            else:
                cand = [k - step, k + step]
        elif c >= START_CLASS:
            cand = [45, 50, 55, 60, 65] if k == NEVER else [k - 4, k - 2, k - 1, k + 1, k + 2, k + 4, k + 8, NEVER]
        else:
            cand = [1, 3, 5, 10, 15] if k == NEVER else [k - 4, k - 2, k - 1, k + 1, k + 2, k + 4, k + 8, 1, NEVER]
        if c >= START_CLASS:
            cand = [a for a in cand if a == NEVER or AGE_MIN <= a <= AGE_MAX]
        else:
            cand = [a for a in cand if a == NEVER or 1 <= a <= 40]
        return [a for a in dict.fromkeys(cand) if a != k]

    # -- io / display -----------------------------------------------------
    def to_dict(self):
        return dict(first_age=self.first_age.tolist(), interval=self.interval.tolist())

    @staticmethod
    def from_dict(d):
        return SMDPPolicy(np.array(d['first_age']), np.array(d['interval']))

    def save(self, path, meta=None):
        with open(path, 'w') as f:
            json.dump(dict(policy=self.to_dict(), meta=meta or {}), f, indent=1)

    @staticmethod
    def load(path):
        d = json.load(open(path))
        return SMDPPolicy.from_dict(d['policy']), d.get('meta', {})

    def describe(self):
        def kk(k):
            return 'never' if k == NEVER else f'{k:2d}y'
        lines = [f"first colonoscopy: male {kk(self.first_age[0]) if self.first_age[0] == NEVER else self.first_age[0]}, "
                 f"female {kk(self.first_age[1]) if self.first_age[1] == NEVER else self.first_age[1]}",
                 'next interval by (finding, prior history) x age band ' + ' '.join(f'{lo}-{hi}' for lo, hi in AGE_BANDS)]
        for s in range(2):
            for f in range(N_FINDINGS):
                for h in range(N_HIST):
                    row = ' '.join(f'{kk(self.interval[s, f, h, b]):>6s}' for b in range(N_BANDS))
                    lines.append(f"  {'M' if s == 0 else 'F'} {FINDING_NAMES[f]:7s} {HIST_NAMES[h]:21s} {row}")
        return '\n'.join(lines)

    def schedule_paths(self):
        """Canonical schedules (as in describe_policy of the tabular agent)."""
        out = []
        for sex, sname in ((1, 'male'), (2, 'female')):
            y0 = self.start_age(sex)
            if y0 == NEVER_AGE:
                out.append(f'[{sname}] never screened'); continue
            out.append(f'[{sname}] first colonoscopy at {y0}')
            for f in range(N_FINDINGS):
                path = [y0]; y = y0; n_pos, worst = 0, 0
                fnd = f
                for _ in range(10):
                    h = int(hist_prior(n_pos, worst))
                    ny = self.next_age(sex, y, fnd, h)
                    n_pos += int(fnd != F_NORMAL); worst = max(worst, fnd)
                    if ny == NEVER_AGE:
                        break
                    path.append(ny); y = ny; fnd = F_NORMAL
                out.append(f'   first finding = {FINDING_NAMES[f]:7s}, then normal: ' + ', '.join(map(str, path)))
            path = [y0]; y = y0; n_pos, worst = 0, 0
            for _ in range(10):
                h = int(hist_prior(n_pos, worst)); ny = self.next_age(sex, y, 1, h)
                n_pos += 1; worst = max(worst, 1)
                if ny == NEVER_AGE:
                    break
                path.append(ny); y = ny
            out.append('   adenoma at every colonoscopy:            ' + ', '.join(map(str, path)))
        return '\n'.join(out)


def rule_policy(start=52, intervals=(10, 5, 3, 3)):
    """The finding-based rule as an SMDPPolicy (for comparison / init)."""
    p = SMDPPolicy(first_age=[start, start])
    for f in range(N_FINDINGS):
        p.interval[:, f, :, :] = intervals[f]
    return p
