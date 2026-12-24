"""Observed (agent-side) state of the annual decision process.

At every decision epoch (age y, q == 1) the agent sees ONLY what a real
screening programme would know about the person:

    age      y in AGE_MIN..AGE_MAX
    sex      1 male / 2 female
    tau      years since the last colonoscopy: NEVER (no colonoscopy yet) or
             1..TAU_CAP (TAU_CAP = "TAU_CAP or more")   <- required dimension
    last     finding at the last colonoscopy (normal/adenoma/multi/advad)
             (only meaningful when tau != NEVER)          <- required dimension
    n_colo   number of previous colonoscopies, capped (0 iff tau == NEVER)
    n_pos    number of previous colonoscopies that found >= 1 adenoma, capped
    worst    worst finding ever (normal/adenoma/multi/advad)
    risk     (optional) an observed baseline risk class, off by default

The true colon state (polyps, undetected cancer) and the latent adenoma-risk
multiplier stay hidden: the process is a POMDP and the history summary
(n_colo, n_pos, worst) is the agent's memory of what its own colonoscopies
revealed -- the model-free stand-in for the belief state of a POMDP solver.

Cells are integers in a mixed-radix code so that Q-tables are dense numpy
arrays; `coarse_maps()` returns the parent-cell maps used for hierarchical
back-off (shrinkage) of sparsely visited cells.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .common import AGE_MIN, AGE_MAX, N_AGES, N_FINDINGS, FINDING_NAMES

TAU_NEVER = 0            # tau code 0 = never screened; codes 1..TAU_CAP = years
TAU_CAP = 16             # tau >= 16 pooled (the DP pipeline pooled >= 13)
# tau groups for back-off (code -> group)
TAU_GROUP_EDGES = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (6, 8), (9, 12), (13, TAU_CAP)]


def tau_group_of(tau_code):
    tau_code = np.asarray(tau_code)
    g = np.zeros(tau_code.shape, dtype=np.int64)
    for i, (lo, hi) in enumerate(TAU_GROUP_EDGES):
        g[(tau_code >= lo) & (tau_code <= hi)] = i
    return g


@dataclass
class ObsSpec:
    """Factor sizes of the observed state (change here to ablate features)."""
    n_colo_cap: int = 3          # n_colo levels: 0,1,2,3+  -> size cap+1
    n_pos_cap: int = 2           # n_pos levels: 0,1,2+
    use_worst: bool = True       # worst-ever finding (4 levels) or dropped
    n_risk: int = 1              # observed risk classes (1 = not observed)
    tau_cap: int = TAU_CAP
    # keep n_colo at EVERY back-off level (needed with a colonoscopy budget: the
    # remaining budget must never be pooled away, or exhausted-budget cells
    # inherit the value of cells that can still screen)
    keep_n_colo: bool = False

    # derived
    sizes: dict = field(init=False)
    radix: dict = field(init=False)
    n_cells: int = field(init=False)

    def __post_init__(self):
        self.sizes = {
            'age': N_AGES,
            'sex': 2,
            'tau': self.tau_cap + 1,
            'last': N_FINDINGS,
            'n_colo': self.n_colo_cap + 1,
            'n_pos': self.n_pos_cap + 1,
            'worst': N_FINDINGS if self.use_worst else 1,
            'risk': max(1, int(self.n_risk)),
        }
        self.factors = list(self.sizes.keys())
        r = {}
        m = 1
        for f in reversed(self.factors):
            r[f] = m
            m *= self.sizes[f]
        self.radix = r
        self.n_cells = m

    # -- encoding ---------------------------------------------------------
    def encode(self, age, sex, tau, last, n_colo, n_pos, worst=0, risk=0):
        """Vectorised (or scalar) cell index. tau is the *code* (0 = never)."""
        age = np.asarray(age, np.int64) - AGE_MIN
        sex = np.asarray(sex, np.int64) - 1
        tau = np.minimum(np.asarray(tau, np.int64), self.tau_cap)
        last = np.where(tau == TAU_NEVER, 0, np.asarray(last, np.int64))
        n_colo = np.minimum(np.asarray(n_colo, np.int64), self.n_colo_cap)
        n_pos = np.minimum(np.asarray(n_pos, np.int64), self.n_pos_cap)
        worst = np.asarray(worst, np.int64) if self.use_worst else np.zeros_like(tau)
        risk = np.asarray(risk, np.int64) if self.sizes['risk'] > 1 else np.zeros_like(tau)
        idx = (age * self.radix['age'] + sex * self.radix['sex'] + tau * self.radix['tau']
               + last * self.radix['last'] + n_colo * self.radix['n_colo']
               + n_pos * self.radix['n_pos'] + worst * self.radix['worst'] + risk * self.radix['risk'])
        return idx

    def decode(self, cell):
        """cell index -> dict of factor values (age in years, sex 1/2)."""
        cell = np.asarray(cell, np.int64)
        out = {}
        for f in self.factors:
            out[f] = (cell // self.radix[f]) % self.sizes[f]
        out['age'] = out['age'] + AGE_MIN
        out['sex'] = out['sex'] + 1
        return out

    def age_of(self, cell):
        return (np.asarray(cell, np.int64) // self.radix['age']) % self.sizes['age'] + AGE_MIN

    def cells_of_age(self, age):
        """All cell indices whose age factor equals `age` (contiguous block)."""
        a = age - AGE_MIN
        return np.arange(a * self.radix['age'], (a + 1) * self.radix['age'])

    def name(self, cell) -> str:
        d = self.decode(int(cell))
        tau = int(d['tau'])
        s = f"age{int(d['age'])} {'M' if d['sex'] == 1 else 'F'} "
        if tau == TAU_NEVER:
            s += 'never'
        else:
            s += f"tau{tau}{'+' if tau == self.tau_cap else ''} last={FINDING_NAMES[int(d['last'])]} "
            s += f"n_colo={int(d['n_colo'])}{'+' if d['n_colo'] == self.n_colo_cap else ''} "
            s += f"n_pos={int(d['n_pos'])}{'+' if d['n_pos'] == self.n_pos_cap else ''}"
            if self.use_worst:
                s += f" worst={FINDING_NAMES[int(d['worst'])]}"
        if self.sizes['risk'] > 1:
            s += f" risk={int(d['risk'])}"
        return s

    # -- back-off hierarchy ----------------------------------------------
    def coarse_maps(self):
        """List of (n_parent_cells, cell -> parent index) from finest to
        coarsest. Level k of the shrinkage estimator pools everything that
        level k-1 distinguishes except the dropped factors:
            1: drop n_colo
            2: drop n_colo, n_pos, worst          (age, sex, tau, last, risk)
            3: ... and tau -> tau group
            4: ... and age -> 3-year bands
            5: ... and drop risk, sex             (age band, tau group, last)
        """
        cells = np.arange(self.n_cells)
        d = self.decode(cells)
        age = d['age'] - AGE_MIN
        sex = d['sex'] - 1
        tau = d['tau']; last = d['last']; n_pos = d['n_pos']; worst = d['worst']; risk = d['risk']
        tg = tau_group_of(tau)
        n_tg = len(TAU_GROUP_EDGES)
        ab = age // 3
        n_ab = (N_AGES + 2) // 3
        S = self.sizes
        maps = []

        def add(*factors):
            # factors: list of (values, size) -> mixed radix parent index
            if self.keep_n_colo:
                factors = factors + ((d['n_colo'], S['n_colo']),)
            idx = np.zeros(self.n_cells, np.int64)
            n = 1
            for vals, size in factors:
                idx = idx * size + vals
                n *= size
            maps.append((n, idx))

        add((age, N_AGES), (sex, 2), (tau, S['tau']), (last, S['last']), (n_pos, S['n_pos']), (worst, S['worst']), (risk, S['risk']))
        add((age, N_AGES), (sex, 2), (tau, S['tau']), (last, S['last']), (risk, S['risk']))
        add((age, N_AGES), (sex, 2), (tg, n_tg), (last, S['last']), (risk, S['risk']))
        add((ab, n_ab), (sex, 2), (tg, n_tg), (last, S['last']), (risk, S['risk']))
        add((ab, n_ab), (tg, n_tg), (last, S['last']))
        return maps


DEFAULT_SPEC = ObsSpec()
