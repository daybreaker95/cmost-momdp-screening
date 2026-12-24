"""Policy hooks for the instrumented engine (NumberCrunching_policy).

Engine protocol, once per person z per year y at q == 1 for AGE_MIN <= y <=
AGE_MAX while alive & included:

    s_true = engine 18-state BEFORE any colonoscopy
    a      = hook.decide_one(z, y, s_true)      # 0 WAIT / 1 SCREEN
    (if a == 1 the engine performs a screening colonoscopy)
    o      = hook.obs(a, s_true, info)          # info = what the engine really found
    hook.step_update(z, a, o, y)

All hooks keep their own numpy Generator for exploration / adherence so the
engine's global RNG stream stays paired across arms.

Hooks here:
    TablePolicyHook   the RL agent: a per-cell action table over ObsSpec cells,
                      with SMDP-style exploration (random next interval / stop)
                      and an optional random-schedule sub-population
    FixedScheduleHook fixed ages (no re-screening after a diagnosis)
    FindingRuleHook   guideline-style rule: next interval depends on the last finding
Every hook logs each colonoscopy (z, y, finding or exit) so that the annual
observed-state rows can be reconstructed exactly after the run.
"""
from __future__ import annotations

import numpy as np

from .common import (E_D, WAIT, SCREEN, F_NORMAL, F_ADENOMA, F_MULTI, F_ADVAD,
                     N_FINDINGS, AGE_MIN, AGE_MAX, finding_from_info)
from .obs import ObsSpec, TAU_NEVER

EXIT = -1          # colonoscopy outcome code: cancer detected or complication death
NEVER_YEAR = -1000


class _BaseHook:
    wants_info = True

    def __init__(self, n, seed=0):
        self.n = int(n)
        self.rng = np.random.default_rng(int(seed) + 7919)
        self.diagnosed = np.zeros(self.n, dtype=bool)
        self.log_z, self.log_y, self.log_o = [], [], []
        self._cur = None

    def obs(self, a, s_true, info=None):
        z, y = self._cur
        if s_true in E_D:
            return EXIT
        if a == SCREEN:
            if info['cancer_detected'] or info['comp_death']:
                o = EXIT
            else:
                o = finding_from_info(info)
            self.log_z.append(z); self.log_y.append(y); self.log_o.append(o)
            return o
        return -2          # WAIT: nothing observed

    def log_arrays(self):
        return dict(log_z=np.asarray(self.log_z, np.int32), log_y=np.asarray(self.log_y, np.int16),
                    log_o=np.asarray(self.log_o, np.int8))


class FixedScheduleHook(_BaseHook):
    """SCREEN at fixed ages with probability `adherence`; diagnosed persons
    are never re-screened (as in any real programme)."""

    def __init__(self, n, ages, seed=0, adherence=1.0, catch_up=False):
        super().__init__(n, seed)
        self.ages = set(int(a) for a in ages)
        self.adherence = float(adherence)
        self.catch_up = bool(catch_up)                 # re-offer a missed examination every year until attended
        self.pending = np.zeros(self.n, bool)

    def decide_one(self, z, y, s_true=None):
        self._cur = (z, y)
        if s_true is not None and s_true in E_D:
            self.diagnosed[z] = True
        due = (y in self.ages) or (self.catch_up and self.pending[z])
        if self.diagnosed[z] or not due:
            return WAIT
        if self.adherence < 1.0 and self.rng.random() >= self.adherence:
            self.pending[z] = self.catch_up
            return WAIT
        self.pending[z] = False
        return SCREEN

    def step_update(self, z, a, o, y):
        if o == EXIT:
            self.diagnosed[z] = True


class FindingRuleHook(_BaseHook):
    """First colonoscopy at `start`; afterwards the next interval depends on the
    last finding only: intervals[finding] years. Stops after age_max."""

    def __init__(self, n, start=50, intervals=(10, 5, 3, 3), age_max=AGE_MAX, seed=0):
        super().__init__(n, seed)
        self.start, self.iv, self.age_max = int(start), tuple(int(v) for v in intervals), int(age_max)
        self.next_age = np.full(self.n, self.start, dtype=np.int16)

    def decide_one(self, z, y, s_true=None):
        self._cur = (z, y)
        if s_true is not None and s_true in E_D:
            self.diagnosed[z] = True
        if self.diagnosed[z] or y > self.age_max:
            return WAIT
        return SCREEN if y >= self.next_age[z] else WAIT

    def step_update(self, z, a, o, y):
        if o == EXIT:
            self.diagnosed[z] = True
        elif a == SCREEN:
            self.next_age[z] = y + self.iv[int(o)]


class TablePolicyHook(_BaseHook):
    """The RL agent's hook.

    table      : int8 array over ObsSpec cells, 0 WAIT / 1 SCREEN (greedy policy)
    spec       : ObsSpec used to build the table
    eps        : SMDP-style exploration -- at each decision point (age AGE_MIN
                 for never-screened persons, and right after every colonoscopy)
                 with probability eps the next colonoscopy is scheduled at a
                 random interval k ~ U{1..k_max} (or never, with prob p_stop
                 within the exploring draw) instead of following the table
    p_random   : fraction of persons that follow a fully random schedule
                 (first age ~ U{rand_age_lo..rand_age_hi}, then intervals
                 ~ U{1..k_max}) -- broad coverage of the observed-state space
    adherence  : probability that a table-scheduled colonoscopy is attended
    risk_class : optional per-person observed risk class (spec.n_risk > 1)
    """

    def __init__(self, n, table, spec: ObsSpec, sex, seed=0, eps=0.0, k_max=25, p_stop=0.1,
                 p_random=0.0, rand_age_lo=AGE_MIN, rand_age_hi=75, adherence=1.0, risk_class=None,
                 max_colo=0, min_gap=0):
        super().__init__(n, seed)
        self.table = np.asarray(table, np.int8)
        # hard action constraints (also applied to exploratory colonoscopies):
        # budget of max_colo programme colonoscopies, minimum interval min_gap years
        self.max_colo, self.min_gap = int(max_colo), int(min_gap)
        self.n_blocked = 0
        self.spec = spec
        self.sex = np.asarray(sex).astype(np.int8)
        self.eps, self.k_max, self.p_stop = float(eps), int(k_max), float(p_stop)
        self.adherence = float(adherence)
        self.risk = np.zeros(self.n, np.int8) if risk_class is None else np.asarray(risk_class).astype(np.int8)
        # observed memory
        self.last_year = np.full(self.n, NEVER_YEAR, dtype=np.int32)
        self.last = np.zeros(self.n, dtype=np.int8)
        self.n_colo = np.zeros(self.n, dtype=np.int16)
        self.n_pos = np.zeros(self.n, dtype=np.int16)
        self.worst = np.zeros(self.n, dtype=np.int8)
        # exploration state: explore_due[z] > 0 -> the person is on an explicit
        # exploratory schedule until that age (10**6 = never again)
        self.explore_due = np.zeros(self.n, dtype=np.int32)
        self.mode_random = np.zeros(self.n, dtype=bool)
        if p_random > 0:
            self.mode_random = self.rng.random(self.n) < p_random
            first = self.rng.integers(rand_age_lo, rand_age_hi + 1, size=self.n)
            self.explore_due[self.mode_random] = first[self.mode_random]
        self.n_explore_draws = 0
        self.n_screen = np.zeros(self.n, dtype=np.int16)
        self.n_missed = 0

    # -- helpers ------------------------------------------------------------
    def _draw_explore(self, z, y):
        """Schedule an exploratory next colonoscopy for person z from age y."""
        self.n_explore_draws += 1
        if not self.mode_random[z] and self.rng.random() < self.p_stop:
            self.explore_due[z] = 10 ** 6
        else:
            self.explore_due[z] = y + int(self.rng.integers(1, self.k_max + 1))

    def cell(self, z, y):
        tau = TAU_NEVER if self.last_year[z] == NEVER_YEAR else min(y - int(self.last_year[z]), self.spec.tau_cap)
        return int(self.spec.encode(y, int(self.sex[z]), tau, int(self.last[z]), int(self.n_colo[z]),
                                    int(self.n_pos[z]), int(self.worst[z]), int(self.risk[z])))

    # -- engine protocol ----------------------------------------------------
    def decide_one(self, z, y, s_true=None):
        self._cur = (z, y)
        if s_true is not None and s_true in E_D:
            self.diagnosed[z] = True
        if self.diagnosed[z]:
            return WAIT
        if y == AGE_MIN and self.eps > 0 and not self.mode_random[z] and self.rng.random() < self.eps:
            self._draw_explore(z, y)
        if self.explore_due[z] > 0:
            a = SCREEN if y >= self.explore_due[z] else WAIT
            return WAIT if (a == SCREEN and self._blocked(z, y)) else a
        a = int(self.table[self.cell(z, y)])
        if a == SCREEN and self._blocked(z, y):
            return WAIT
        if a == SCREEN and self.adherence < 1.0 and self.rng.random() >= self.adherence:
            self.n_missed += 1
            return WAIT
        return a

    def _blocked(self, z, y):
        if self.max_colo and self.n_colo[z] >= self.max_colo:
            self.n_blocked += 1
            return True
        if self.min_gap and self.last_year[z] != NEVER_YEAR and y - int(self.last_year[z]) < self.min_gap:
            self.n_blocked += 1
            return True
        return False

    def step_update(self, z, a, o, y):
        if o == EXIT:
            self.diagnosed[z] = True
            return
        if a == SCREEN:
            self.n_screen[z] += 1
            self.last_year[z] = y
            self.last[z] = o
            self.n_colo[z] += 1
            if o != F_NORMAL:
                self.n_pos[z] += 1
            self.worst[z] = max(int(self.worst[z]), int(o))
            # next decision point: exploratory schedule or back to the table
            if self.mode_random[z]:
                self._draw_explore(z, y)
            elif self.eps > 0 and self.rng.random() < self.eps:
                self._draw_explore(z, y)
            else:
                self.explore_due[z] = 0

    def counters(self):
        return dict(n_explore_draws=int(self.n_explore_draws), n_random_persons=int(self.mode_random.sum()),
                    n_missed=int(self.n_missed), screens=int(self.n_screen.sum()), n_blocked=int(self.n_blocked))

    def log_arrays(self):
        d = super().log_arrays()
        d['mode_random'] = self.mode_random.copy()
        return d


class SMDPPolicyHook(_BaseHook):
    """Interval (semi-Markov) policy hook with paired counterfactual branching.

    Originals (slots < n_active) follow `policy` (cmost_rl.smdp.SMDPPolicy).
    At each of an original's interval decisions (age AGE_MIN, and right after
    every colonoscopy) a branch is planned with probability p_branch (at most
    one per person): an alternative next-colonoscopy age is drawn from the
    policy's local-search alternatives, and at the first year where the two
    schedules differ the engine clones the person (same state, same random
    numbers from then on); the clone follows the alternative schedule for that
    one decision and the policy afterwards.  The pair (original, clone) is a
    common-random-number estimate of the advantage of the alternative.

    null_branch=True draws the alternative equal to the greedy action -- every
    pair must then have exactly zero difference (engine CRN self-test).
    """
    wants_info = True

    # relative branch propensity by decision kind: a person can be branched only
    # once, so frequent decisions (the start age, normal findings) must not
    # consume the budget before the rare, clinically decisive ones (advanced /
    # multiple adenomas) occur.  Effective probability = p_branch * weight.
    BRANCH_WEIGHTS = {'start': 0.2, F_NORMAL: 0.35, F_ADENOMA: 1.0, F_MULTI: 1.43, F_ADVAD: 1.43}

    def __init__(self, n_active, n_total, policy, sex, seed=0, p_branch=0.0, null_branch=False, adherence=1.0,
                 step=None, branch_weights=None, swap_roles=False):
        from .smdp import NEVER_AGE
        super().__init__(n_total, seed)
        self.policy = policy
        self.step = step
        self.swap_roles = bool(swap_roles)     # diagnostic: clone follows the policy, original takes the alternative
        self.branch_weights = dict(self.BRANCH_WEIGHTS)
        if branch_weights:
            self.branch_weights.update({(int(k) if str(k).isdigit() else k): float(v) for k, v in branch_weights.items()})
        self.n_active = int(n_active)
        self.sex = np.asarray(sex).astype(np.int8)
        self.p_branch = float(p_branch)
        self.null_branch = null_branch if null_branch == 'wait' else bool(null_branch)
        self.adherence = float(adherence)
        self.NEVER_AGE = NEVER_AGE
        n = self.n
        self.last_year = np.full(n, NEVER_YEAR, dtype=np.int32)
        self.last = np.zeros(n, dtype=np.int8)
        self.n_pos = np.zeros(n, dtype=np.int16)
        self.worst = np.zeros(n, dtype=np.int8)
        self.next_due = np.full(n, NEVER_AGE, dtype=np.int64)
        self.last_cls = np.full(n, -1, dtype=np.int32)
        # branch bookkeeping (per original: the plan; per clone: the record)
        self.branched = np.zeros(n, dtype=bool)
        self.plan_year = np.full(n, -1, dtype=np.int32)
        self.plan_alt = np.full(n, NEVER_AGE, dtype=np.int64)
        self.plan_cls = np.full(n, -1, dtype=np.int32)
        self.plan_kg = np.full(n, NEVER_AGE, dtype=np.int64)
        self.plan_kpol = np.zeros(n, dtype=np.int32)     # policy action code at the plan (NEVER = 0 or k / start age)
        self.plan_kalt = np.zeros(n, dtype=np.int32)     # intended alternative code
        self.is_clone = np.zeros(n, dtype=bool)
        self.clone_of = np.full(n, -1, dtype=np.int32)
        self.b_year = np.full(n, -1, dtype=np.int32)
        self.b_cls = np.full(n, -1, dtype=np.int32)
        self.b_kg = np.full(n, NEVER_AGE, dtype=np.int64)      # greedy next age (absolute) or NEVER_AGE
        self.b_ka = np.full(n, NEVER_AGE, dtype=np.int64)      # alternative next age or NEVER_AGE
        self.b_kpol = np.zeros(n, dtype=np.int32)              # policy action code (NEVER=0 / k / start age)
        self.b_kalt = np.zeros(n, dtype=np.int32)              # intended alternative code
        self.clone_ptr = self.n_active
        self.branch_fn = None
        self.n_branches = 0
        self.n_screen = np.zeros(n, dtype=np.int16)

    def bind_engine(self, branch=None):
        self.branch_fn = branch

    # -- policy application ---------------------------------------------
    def _plan_branch(self, z, y, cls, greedy_age):
        from .smdp import NEVER, START_CLASS
        if self.p_branch <= 0 or self.branched[z] or self.branch_fn is None or self.is_clone[z]:
            return
        kind = 'start' if cls >= START_CLASS else int(self.last[z])
        if self.rng.random() >= min(1.0, self.p_branch * self.branch_weights.get(kind, 1.0)):
            return
        if cls >= START_CLASS:
            k = 0 if greedy_age == self.NEVER_AGE else int(greedy_age)
            alts = self.policy.alternatives(cls, k, self.step)
            to_age = lambda a: self.NEVER_AGE if a == NEVER else int(a)
        else:
            k = 0 if greedy_age == self.NEVER_AGE else int(greedy_age - y)
            alts = self.policy.alternatives(cls, k, self.step)
            to_age = lambda a: self.NEVER_AGE if (a == NEVER or y + a > AGE_MAX) else int(y + a)
        if not alts:
            return
        alt_k = alts[int(self.rng.integers(len(alts)))]
        alt_age = to_age(alt_k) if not self.null_branch else int(greedy_age)
        if alt_age == greedy_age and not self.null_branch:
            return
        by = min(greedy_age, alt_age)
        if self.null_branch == 'wait' and greedy_age != self.NEVER_AGE and greedy_age > y + 1:
            by = y + 1          # diagnostic: clone created at a WAIT year, same schedule afterwards
        if by == self.NEVER_AGE or by > AGE_MAX or by < y:
            return
        self.branched[z] = True
        self.plan_year[z] = by; self.plan_alt[z] = alt_age; self.plan_cls[z] = cls; self.plan_kg[z] = greedy_age
        self.plan_kpol[z] = k; self.plan_kalt[z] = (k if self.null_branch else int(alt_k))

    def _after_screen(self, z, y, o):
        from .smdp import hist_prior, class_index, band_of
        h = int(hist_prior(self.n_pos[z], self.worst[z]))
        cls = int(class_index(int(self.sex[z]), int(o), h, int(band_of(y))))
        self.next_due[z] = self.policy.next_age(int(self.sex[z]), y, int(o), h)
        self.last_cls[z] = cls
        self.last_year[z] = y
        self.last[z] = o
        self.n_pos[z] += int(o != F_NORMAL)
        self.worst[z] = max(int(self.worst[z]), int(o))
        self.n_screen[z] += 1

    def _do_branch(self, z, y):
        z2 = self.clone_ptr
        self.clone_ptr += 1
        alt = int(self.plan_alt[z])
        if self.swap_roles:
            # the clone takes the POLICY's next age and the original the alternative
            pol_next = int(self.next_due[z])
            self.next_due[z] = alt
            alt = pol_next
        alt_action = SCREEN if alt == y else WAIT
        s2, info2 = self.branch_fn(z, z2, alt_action, y, 1)
        # clone memory = original's memory at this moment
        for arr in (self.last_year, self.last, self.n_pos, self.worst, self.last_cls, self.diagnosed, self.sex):
            arr[z2] = arr[z]
        self.next_due[z2] = self.plan_kg[z] if not self.swap_roles else int(self.plan_alt[z])
        self.is_clone[z2] = True; self.clone_of[z2] = z
        self.b_year[z2] = y; self.b_cls[z2] = self.plan_cls[z]; self.b_kg[z2] = self.plan_kg[z]; self.b_ka[z2] = alt
        self.b_kpol[z2] = self.plan_kpol[z]; self.b_kalt[z2] = self.plan_kalt[z]
        self.n_branches += 1
        if alt_action == SCREEN:
            if info2['cancer_detected'] or info2['comp_death']:
                o2 = EXIT
                self.diagnosed[z2] = True
            else:
                o2 = finding_from_info(info2)
                self._after_screen(z2, y, o2)
            self.log_z.append(z2); self.log_y.append(y); self.log_o.append(o2)
        else:
            self.next_due[z2] = alt

    def decide_one(self, z, y, s_true=None):
        from .smdp import START_CLASS
        self._cur = (z, y)
        if s_true is not None and s_true in E_D:
            self.diagnosed[z] = True
        if self.diagnosed[z]:
            return WAIT
        if not self.is_clone[z] and y == AGE_MIN and self.last_year[z] == NEVER_YEAR:
            sa = self.policy.start_age(int(self.sex[z]))
            self.next_due[z] = sa
            self._plan_branch(z, y, START_CLASS + int(self.sex[z]) - 1, sa)
        if (not self.is_clone[z]) and self.plan_year[z] == y and self.clone_ptr < self.n:
            self._do_branch(z, y)
        if y >= self.next_due[z]:
            if self.adherence < 1.0 and self.rng.random() >= self.adherence:
                return WAIT
            return SCREEN
        return WAIT

    def step_update(self, z, a, o, y):
        if o == EXIT:
            self.diagnosed[z] = True
            return
        if a == SCREEN:
            self._after_screen(z, y, o)
            if not self.is_clone[z]:
                self._plan_branch(z, y, int(self.last_cls[z]), int(self.next_due[z]))

    def counters(self):
        return dict(n_branches=int(self.n_branches), screens=int(self.n_screen[:self.n_active].sum()),
                    clone_slots_used=int(self.clone_ptr - self.n_active))

    def log_arrays(self):
        d = super().log_arrays()
        d.update(is_clone=self.is_clone.copy(), clone_of=self.clone_of.copy(), b_year=self.b_year.copy(),
                 b_cls=self.b_cls.copy(), b_kg=self.b_kg.copy(), b_ka=self.b_ka.copy(),
                 b_kpol=self.b_kpol.copy(), b_kalt=self.b_kalt.copy())
        return d


def build_hook(arm: dict, n: int, sex: np.ndarray, seed: int, risk_class=None):
    """Instantiate a hook from an arm description (JSON-serialisable dict).

    kinds: none | fixed(ages, adherence) | rule(start, intervals, age_max)
           | table(table (array) or table_path, spec kwargs, eps, k_max, p_stop,
                   p_random, rand_age_lo, rand_age_hi, adherence)
    """
    kind = arm['kind']
    if kind == 'none':
        return None
    if kind == 'smdp':
        from .smdp import SMDPPolicy
        pol = SMDPPolicy.from_dict(arm['policy']) if 'policy' in arm else SMDPPolicy.load(arm['policy_path'])[0]
        n_total = len(sex)
        return SMDPPolicyHook(n, n_total, pol, sex, seed=seed, p_branch=arm.get('p_branch', 0.0),
                              null_branch=arm.get('null_branch', False), adherence=arm.get('adherence', 1.0),
                              step=arm.get('step'), branch_weights=arm.get('branch_weights'),
                              swap_roles=arm.get('swap_roles', False))
    if kind == 'fixed':
        return FixedScheduleHook(n, arm['ages'], seed=seed, adherence=arm.get('adherence', 1.0),
                                 catch_up=arm.get('catch_up', False))
    if kind == 'rule':
        return FindingRuleHook(n, start=arm.get('start', 50), intervals=tuple(arm.get('intervals', (10, 5, 3, 3))),
                               age_max=arm.get('age_max', AGE_MAX), seed=seed)
    if kind == 'table':
        spec = ObsSpec(**arm.get('spec', {}))
        if 'table' in arm and arm['table'] is not None:
            table = np.asarray(arm['table'], np.int8)
        elif arm.get('table_path'):
            table = np.load(arm['table_path'])['table'].astype(np.int8)
        else:
            table = np.zeros(spec.n_cells, np.int8)       # pure exploration / never screen
        assert len(table) == spec.n_cells, 'policy table does not match ObsSpec'
        return TablePolicyHook(n, table, spec, sex, seed=seed, eps=arm.get('eps', 0.0),
                               k_max=arm.get('k_max', 25), p_stop=arm.get('p_stop', 0.1),
                               p_random=arm.get('p_random', 0.0), rand_age_lo=arm.get('rand_age_lo', AGE_MIN),
                               rand_age_hi=arm.get('rand_age_hi', 75), adherence=arm.get('adherence', 1.0),
                               risk_class=risk_class, max_colo=arm.get('max_colo', 0), min_gap=arm.get('min_gap', 0))
    raise ValueError(f'unknown arm kind {kind!r}')
