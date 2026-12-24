"""Tabular fitted-Q iteration on the observed annual decision process.

Why tabular, and why this variant
---------------------------------
* The agent's state is a finite cell (age x sex x tau x last finding x
  history summary), so Q(cell, action) is a dense table.  No function
  approximation error, no learning-rate schedule, no target network.
* The state carries the age, so the transition graph is a DAG: the Bellman
  backup is done in ONE backward sweep over ages (age 80 -> 40).  Each Q entry
  is a *plain average of targets* r + V(next) with V already final for the
  next age.  This is fitted-Q iteration converged in a single pass.
* Experience is stored as SUFFICIENT STATISTICS, aggregated by
  (cell, action, next cell): a count and the sums of the exit-cost components.
  The size of this "replay buffer" is bounded by the number of distinct
  transitions (~10^5-10^6), not by the number of simulated lives, so it can
  absorb millions of persons -- the answer to "how big must the buffer be to
  learn a history-dependent policy".  Rewards are re-derived from the sums for
  any (lambda, weights), so the same experience serves the whole lambda sweep.
* Rare-outcome noise is handled by (i) exact Rao-Blackwellisation of the
  post-diagnosis death lottery (exit values), (ii) massive batches, and
  (iii) hierarchical shrinkage: the estimate of a sparse cell is pulled
  towards its parents (drop history factors -> pool tau groups -> pool ages),
  with a data-dependent weight n / (n + kappa).
* The max operator over noisy estimates is the classical source of
  over-estimation.  Three guards: (a) an untried action never defaults to
  the optimistic value 0 -- it inherits a pessimistic "no benefit" prior
  (`_layer_fallback`); (b) shrinkage bounds the noise of sparse cells;
  (c) `fit_q_double` splits the experience by person into two halves and
  selects the action on one half while valuing it on the other (batch
  double Q-learning).  `fit_q(..., policy_table=t)` is the on-policy backup
  of a fixed table, which reproduces the realised mean cost of that table's
  own roll-outs exactly (kappa = 0) -- the identity used as the unit test.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict

import numpy as np

from ..common import AGE_MIN, AGE_MAX, N_AGES, WAIT, SCREEN, N_ACTIONS, POLICIES, FINDING_NAMES
from ..obs import ObsSpec, TAU_NEVER
from ..transitions import Rows, RewardSpec


# ---------------------------------------------------------------------------
# Aggregated experience
# ---------------------------------------------------------------------------
class Experience:
    """Transitions aggregated by (cell, action, next). `next` = -1 for terminal.

    Per key: count, n_dx (diagnosis exits), sum_pdeath (sum of P(CRC death |
    dx) over those exits), n_comp (complication deaths).  These are the
    lambda- and weight-free sufficient statistics of the reward.
    """

    def __init__(self, spec: ObsSpec):
        self.spec = spec
        self.key = np.zeros(0, np.int64)
        self.count = np.zeros(0, np.float64)
        self.n_dx = np.zeros(0, np.float64)
        self.sum_pdeath = np.zeros(0, np.float64)
        self.n_comp = np.zeros(0, np.float64)
        self.n_persons = 0
        self.n_rows = 0
        self._K = self.spec.n_cells + 1

    # key <-> (cell, a, next)
    def _mk(self, cell, a, nxt):
        return (cell.astype(np.int64) * N_ACTIONS + a.astype(np.int64)) * self._K + (nxt.astype(np.int64) + 1)

    def unpack(self):
        nxt = self.key % self._K - 1
        ca = self.key // self._K
        return ca // N_ACTIONS, ca % N_ACTIONS, nxt

    def add_rows(self, rows: Rows, exit_dx: np.ndarray, exit_pdeath: np.ndarray, exit_comp: np.ndarray):
        """rows plus, per row, the exit-cost components (0 for non-last rows)."""
        k = self._mk(rows.cell, rows.action, rows.next)
        uk, inv = np.unique(k, return_inverse=True)
        cnt = np.bincount(inv, minlength=len(uk)).astype(float)
        ndx = np.bincount(inv, weights=exit_dx, minlength=len(uk))
        spd = np.bincount(inv, weights=exit_pdeath, minlength=len(uk))
        ncp = np.bincount(inv, weights=exit_comp, minlength=len(uk))
        self._merge(uk, cnt, ndx, spd, ncp)
        self.n_rows += len(k)
        self.n_persons += len(rows.person_cost)

    def _merge(self, uk, cnt, ndx, spd, ncp):
        allk = np.concatenate([self.key, uk])
        u, inv = np.unique(allk, return_inverse=True)
        self.count = np.bincount(inv, weights=np.concatenate([self.count, cnt]), minlength=len(u))
        self.n_dx = np.bincount(inv, weights=np.concatenate([self.n_dx, ndx]), minlength=len(u))
        self.sum_pdeath = np.bincount(inv, weights=np.concatenate([self.sum_pdeath, spd]), minlength=len(u))
        self.n_comp = np.bincount(inv, weights=np.concatenate([self.n_comp, ncp]), minlength=len(u))
        self.key = u

    def merge(self, other: 'Experience'):
        self._merge(other.key, other.count, other.n_dx, other.sum_pdeath, other.n_comp)
        self.n_rows += other.n_rows
        self.n_persons += other.n_persons

    def reward_sum(self, rs: RewardSpec, a):
        lam = rs.lam if not getattr(rs, 'disc', 0.0) else rs.lam_at(self.spec.age_of(self.unpack()[0]))
        return (-lam * a * self.count
                - rs.w_inc * self.n_dx - rs.w_death * self.sum_pdeath - rs.w_comp * self.n_comp)

    def save(self, path):
        np.savez_compressed(path, key=self.key, count=self.count, n_dx=self.n_dx, sum_pdeath=self.sum_pdeath,
                            n_comp=self.n_comp, n_persons=self.n_persons, n_rows=self.n_rows,
                            spec=json.dumps(spec_kwargs(self.spec)))

    @staticmethod
    def load(path) -> 'Experience':
        z = np.load(path, allow_pickle=True)
        e = Experience(ObsSpec(**json.loads(str(z['spec']))))
        e.key, e.count, e.n_dx, e.sum_pdeath, e.n_comp = z['key'], z['count'], z['n_dx'], z['sum_pdeath'], z['n_comp']
        e.n_persons, e.n_rows = int(z['n_persons']), int(z['n_rows'])
        return e

    def __len__(self):
        return len(self.key)


def spec_kwargs(spec: ObsSpec) -> dict:
    d = dict(n_colo_cap=spec.n_colo_cap, n_pos_cap=spec.n_pos_cap, use_worst=spec.use_worst,
             n_risk=spec.n_risk, tau_cap=spec.tau_cap)
    if getattr(spec, 'keep_n_colo', False):
        d['keep_n_colo'] = True          # only written when set, so earlier cache keys are unchanged
    return d


def experience_from_rows(rows: Rows, spec: ObsSpec, ev, batch, person_mask=None, realised_death=False) -> Experience:
    """Build an Experience from Rows (exit components recomputed per row).
    person_mask: optional boolean per person -> only those persons' rows.
    realised_death: ablation of the Rao-Blackwellised exit cost -- store the
    realised CRC death indicator instead of P(CRC death | sex, age, stage)."""
    from ..common import DC_COMP, DC_CRC
    if person_mask is not None:
        rows = rows.subset(np.asarray(person_mask)[rows.person])
    n = len(rows.person_cost)
    sex = batch['sex'].astype(int); dxy = batch['dx_year'].astype(int); dxs = batch['dx_stage'].astype(int)
    dcause = batch['death_cause'].astype(int)
    last_age = np.full(n, -1); np.maximum.at(last_age, rows.person, rows.age)
    is_last = rows.age == last_age[rows.person]
    p = rows.person
    dx_after = is_last & (dxy[p] > 0) & (dxy[p] >= rows.age)
    exit_dx = dx_after.astype(float)
    exit_pd = np.zeros(len(rows))
    if realised_death:
        exit_pd[dx_after] = (dcause[p[dx_after]] == DC_CRC).astype(float)
    else:
        exit_pd[dx_after] = ev.p_death(sex[p[dx_after]], dxy[p[dx_after]], dxs[p[dx_after]])
    from ..transitions import comp_value
    mcomp = is_last & (dcause[p] == DC_COMP)
    exit_comp = np.zeros(len(rows))
    exit_comp[mcomp] = comp_value(ev, sex[p[mcomp]], rows.age[mcomp])
    e = Experience(spec)
    e.add_rows(rows, exit_dx, exit_pd, exit_comp)
    if person_mask is not None:
        e.n_persons = int(np.asarray(person_mask).sum())
    return e


# ---------------------------------------------------------------------------
# Fitted-Q backward sweep with hierarchical shrinkage
# ---------------------------------------------------------------------------
@dataclass
class FQIConfig:
    kappa: float = 30.0          # shrinkage strength (pseudo-counts of the parent estimate)
    kappa_coarse: float = 30.0   # shrinkage between coarse levels
    margin: float = 0.0          # SCREEN only if Q(S) > Q(W) + margin
    age_bw: int = 0              # age-kernel smoothing half-width (years); 0 = off
    n_passes: int = 60           # max smoothed fitted-Q passes after the backward sweep
    tol: float = 1e-7            # stop the passes when max |V change| < tol
    # action constraints (0 = none): SCREEN is infeasible once n_colo >= max_colo
    # (colonoscopy budget; needs spec.n_colo_cap >= max_colo) or when the last
    # colonoscopy was fewer than min_gap years ago
    max_colo: int = 0
    min_gap: int = 0
    # ablation switches (defaults = the full method)
    double_q: bool = True        # False: each half selects AND values its own argmax (plain max backup)
    support_rule: bool = True    # False: no stay-in-support correction


class QTable:
    def __init__(self, spec: ObsSpec, Q, N, V):
        self.spec, self.Q, self.N, self.V = spec, Q, N, V

    def greedy(self, cfg: FQIConfig = FQIConfig()):
        adv = self.Q[:, SCREEN] - self.Q[:, WAIT]
        table = (adv > cfg.margin).astype(np.int8)
        return table


SUPPORT_LEVEL = 3     # back-off levels counted as "support": same age, up to (age, sex, tau group, last finding)


def _layer_fallback(S0, N0, sel, lam):
    """Per-action prior for (cell, action) pairs that have no data at ANY level
    of the hierarchy: the layer (same age) mean of that action; a SCREEN action
    that was never tried at this age is assumed to bring no benefit
    (Q_wait - lam).  Without this, an untried action would default to 0 =
    the most optimistic value possible (no future cost) and the max operator
    would propagate that optimism through the whole backward sweep."""
    Ns = N0[sel].sum(axis=0); Ss = S0[sel].sum(axis=0)
    fb = np.zeros(N_ACTIONS)
    fb[WAIT] = Ss[WAIT] / Ns[WAIT] if Ns[WAIT] > 0 else 0.0
    fb[SCREEN] = Ss[SCREEN] / Ns[SCREEN] if Ns[SCREEN] > 0 else fb[WAIT] - lam
    return fb


def screen_forbidden(spec: ObsSpec, cells, cfg) -> np.ndarray:
    """Boolean per cell: SCREEN infeasible under cfg.max_colo / cfg.min_gap."""
    cells = np.asarray(cells, np.int64)
    bad = np.zeros(len(cells), bool)
    if not (getattr(cfg, 'max_colo', 0) or getattr(cfg, 'min_gap', 0)):
        return bad
    d = spec.decode(cells)
    if cfg.max_colo:
        assert spec.n_colo_cap >= cfg.max_colo, 'n_colo_cap must be >= max_colo'
        bad |= d['n_colo'] >= cfg.max_colo
    if cfg.min_gap:
        bad |= (d['tau'] != TAU_NEVER) & (d['tau'] < cfg.min_gap)
    return bad


INFEASIBLE_PENALTY = 1e3


def _apply_mask(Q, bad):
    if bad.any():
        Q[bad, SCREEN] = Q[bad, WAIT] - INFEASIBLE_PENALTY
    return Q


def _shrink_layer(S0, N0, maps, kappa, kappa_coarse, sel, lam=0.0, support_rule=True):
    """Shrinkage estimate for the cells `sel` (a contiguous age block) from
    sums S0 / counts N0 over ALL cells (n_cells, 2) with the coarse maps."""
    # parent sums at every level (global bincounts over all cells)
    levels = []
    for (npar, m) in maps:
        S = np.stack([np.bincount(m, weights=S0[:, a], minlength=npar) for a in range(N_ACTIONS)], 1)
        N = np.stack([np.bincount(m, weights=N0[:, a], minlength=npar) for a in range(N_ACTIONS)], 1)
        levels.append((S, N, m))
    fb = _layer_fallback(S0, N0, sel, lam)
    # coarsest first, shrunk towards the per-action layer prior
    S, N, m = levels[-1]
    kc = max(kappa_coarse, 1e-9)
    Qp = (S + kc * fb[None, :]) / (N + kc)
    for (S, N, m), (_, _, m_child) in zip(reversed(levels[:-1]), reversed(levels[1:])):
        # parent of a level-l cell = level-(l+1) cell of any of its member cells:
        # build the map via one representative member
        rep = np.zeros(len(S), np.int64); rep[m] = np.arange(len(m))      # a member cell for each parent
        par = m_child[rep]
        Qp = (S + kappa_coarse * Qp[par]) / (N + kappa_coarse)
    m1 = levels[0][2]
    prior = Qp[m1[sel]]
    if kappa <= 0:
        n = N0[sel]
        Q = np.where(n > 0, S0[sel] / np.maximum(n, 1e-12), prior)
    else:
        Q = (S0[sel] + kappa * prior) / (N0[sel] + kappa)
    # stay-in-support rule: an action with no data at the cell nor at any of
    # the same-age back-off levels (<= SUPPORT_LEVEL) is never preferred to a
    # supported one -- it is valued at the supported action's Q minus a penalty.
    if not support_rule:
        return Q
    sup = N0[sel] > 0
    for (S, N, m) in levels[:SUPPORT_LEVEL]:
        sup = sup | (N[m[sel]] > 0)
    pen = max(lam, 1e-6)
    only_w = sup[:, WAIT] & ~sup[:, SCREEN]
    only_s = sup[:, SCREEN] & ~sup[:, WAIT]
    Q[only_w, SCREEN] = Q[only_w, WAIT] - pen
    Q[only_s, WAIT] = Q[only_s, SCREEN] - pen
    return Q


def _smooth_age(S0, N0, spec: ObsSpec, bw: int):
    """Triangular kernel over the age factor at fixed (all other factors):
    a cell at age y borrows from ages y +- d with weight 1 - d/(bw+1).
    Variance reduction for the age dimension, whose effect on Q is smooth."""
    if bw <= 0:
        return S0, N0
    R = spec.radix['age']
    C = spec.n_cells
    Ss = S0.copy(); Ns = N0.copy()
    for d in range(1, bw + 1):
        w = 1.0 - d / (bw + 1.0)
        k = d * R
        # cells at age y take from age y + d (shift down by k) and y - d (shift up by k)
        Ss[:C - k] += w * S0[k:]; Ns[:C - k] += w * N0[k:]
        Ss[k:] += w * S0[:C - k]; Ns[k:] += w * N0[:C - k]
    return Ss, Ns


def _shrink_all(S0, N0, spec: ObsSpec, maps, kappa, kappa_coarse, lam, age_bw=0):
    """Vectorised shrinkage estimate for ALL cells at once (used by the
    smoothed passes): age-kernel smoothing, per-age fallbacks, hierarchy,
    stay-in-support rule.  Same estimator as _shrink_layer otherwise."""
    S0, N0 = _smooth_age(S0, N0, spec, age_bw)
    C = spec.n_cells
    age_idx = (np.arange(C) // spec.radix['age']) % spec.sizes['age']
    nA = spec.sizes['age']
    # per-age, per-action fallback (layer means; untried SCREEN = WAIT - lam)
    Sa = np.stack([np.bincount(age_idx, weights=S0[:, a], minlength=nA) for a in range(N_ACTIONS)], 1)
    Na = np.stack([np.bincount(age_idx, weights=N0[:, a], minlength=nA) for a in range(N_ACTIONS)], 1)
    fb = np.zeros((nA, N_ACTIONS))
    fb[:, WAIT] = np.where(Na[:, WAIT] > 0, Sa[:, WAIT] / np.maximum(Na[:, WAIT], 1e-12), 0.0)
    fb[:, SCREEN] = np.where(Na[:, SCREEN] > 0, Sa[:, SCREEN] / np.maximum(Na[:, SCREEN], 1e-12), fb[:, WAIT] - lam)
    levels = []
    for (npar, m) in maps:
        S = np.stack([np.bincount(m, weights=S0[:, a], minlength=npar) for a in range(N_ACTIONS)], 1)
        N = np.stack([np.bincount(m, weights=N0[:, a], minlength=npar) for a in range(N_ACTIONS)], 1)
        rep = np.zeros(npar, np.int64); rep[m] = np.arange(C)          # a member cell per parent
        levels.append((S, N, m, rep))
    kc = max(kappa_coarse, 1e-9)
    S, N, m, rep = levels[-1]
    Qp = (S + kc * fb[age_idx[rep]]) / (N + kc)
    for (S, N, m, rep), (_, _, m_child, _) in zip(reversed(levels[:-1]), reversed(levels[1:])):
        par = m_child[rep]
        Qp = (S + kc * Qp[par]) / (N + kc)
    prior = Qp[levels[0][2]]
    if kappa <= 0:
        Q = np.where(N0 > 0, S0 / np.maximum(N0, 1e-12), prior)
    else:
        Q = (S0 + kappa * prior) / (N0 + kappa)
    sup = N0 > 0
    for (S, N, m, rep) in levels[:SUPPORT_LEVEL]:
        sup = sup | (N[m] > 0)
    pen = max(lam, 1e-6)
    only_w = sup[:, WAIT] & ~sup[:, SCREEN]
    only_s = sup[:, SCREEN] & ~sup[:, WAIT]
    Q[only_w, SCREEN] = Q[only_w, WAIT] - pen
    Q[only_s, WAIT] = Q[only_s, SCREEN] - pen
    return Q, N0


def _aggregate_targets(h, V):
    """Sums / counts of the fitted-Q targets of one half under bootstrap V."""
    C = len(V)
    tgt = h['rsum'] + h['cnt'] * np.where(h['nxt'] >= 0, V[np.maximum(h['nxt'], 0)], 0.0)
    S = np.zeros((C, N_ACTIONS)); N = np.zeros((C, N_ACTIONS))
    np.add.at(S, (h['cell'], h['a']), tgt)
    np.add.at(N, (h['cell'], h['a']), h['cnt'])
    return S, N


def fit_q(exp: Experience, rs: RewardSpec, cfg: FQIConfig = FQIConfig(), policy_table=None, verbose=False) -> QTable:
    """Backward sweep. policy_table=None -> optimal (max) backup; otherwise the
    on-policy backup V(c) = Q(c, table[c]) (policy evaluation on this data)."""
    spec = exp.spec
    C = spec.n_cells
    cell, a, nxt = exp.unpack()
    rsum = exp.reward_sum(rs, a)
    cnt = exp.count
    age = spec.age_of(cell)
    maps = spec.coarse_maps()
    Q = np.zeros((C, N_ACTIONS)); N0 = np.zeros((C, N_ACTIONS)); S0 = np.zeros((C, N_ACTIONS))
    V = np.zeros(C)
    order = np.argsort(age, kind='stable')
    cell, a, nxt, rsum, cnt, age = cell[order], a[order], nxt[order], rsum[order], cnt[order], age[order]
    bounds = np.searchsorted(age, np.arange(AGE_MIN, AGE_MAX + 2))
    for y in range(AGE_MAX, AGE_MIN - 1, -1):
        lo, hi = bounds[y - AGE_MIN], bounds[y - AGE_MIN + 1]
        if hi > lo:
            c, aa, nx, r, k = cell[lo:hi], a[lo:hi], nxt[lo:hi], rsum[lo:hi], cnt[lo:hi]
            tgt = r + k * np.where(nx >= 0, V[np.maximum(nx, 0)], 0.0)
            np.add.at(S0, (c, aa), tgt)
            np.add.at(N0, (c, aa), k)
        sel = spec.cells_of_age(y)
        Q[sel] = _apply_mask(_shrink_layer(S0, N0, maps, cfg.kappa, cfg.kappa_coarse, sel, rs.lam_at(y),
                                           getattr(cfg, 'support_rule', True)), screen_forbidden(spec, sel, cfg))
        if policy_table is None:
            V[sel] = Q[sel].max(axis=1)
        else:
            V[sel] = Q[sel, policy_table[sel]]
        if verbose and y % 10 == 0:
            print(f'  fqi age {y}: rows {hi - lo}', flush=True)
    return QTable(spec, Q, N0, V)


def fit_q_double(exp_a: Experience, exp_b: Experience, rs: RewardSpec, cfg: FQIConfig = FQIConfig(),
                 policy_table=None, verbose=False) -> QTable:
    """Double fitted-Q: the experience is split by PERSON into two halves.
    In the backward sweep each half keeps its own Q; the value used for the
    targets of half A is Q_A(c, argmax_a Q_B(c, a)) and vice versa, so the
    action is selected on one half and valued on the other -- the batch form
    of double Q-learning, which removes the first-order over-estimation of
    max over noisy estimates.  Returned Q = average of the two halves, N =
    total counts, V = average of the two cross-valued V's.

    Beyond de-biasing, V_A/V_B under `policy_table` is a cross-fitted,
    honest estimate of that table's value on data it was not selected on."""
    spec = exp_a.spec
    C = spec.n_cells
    maps = spec.coarse_maps()
    halves = []
    for exp in (exp_a, exp_b):
        cell, a, nxt = exp.unpack()
        rsum = exp.reward_sum(rs, a); cnt = exp.count
        age = spec.age_of(cell)
        order = np.argsort(age, kind='stable')
        halves.append(dict(cell=cell[order], a=a[order], nxt=nxt[order], rsum=rsum[order], cnt=cnt[order],
                           age=age[order], S=np.zeros((C, N_ACTIONS)), N=np.zeros((C, N_ACTIONS)),
                           Q=np.zeros((C, N_ACTIONS)), V=np.zeros(C)))
        halves[-1]['bounds'] = np.searchsorted(halves[-1]['age'], np.arange(AGE_MIN, AGE_MAX + 2))
    for y in range(AGE_MAX, AGE_MIN - 1, -1):
        sel = spec.cells_of_age(y)
        bad = screen_forbidden(spec, sel, cfg)
        for h in halves:
            lo, hi = h['bounds'][y - AGE_MIN], h['bounds'][y - AGE_MIN + 1]
            if hi > lo:
                c, aa, nx, r, k = h['cell'][lo:hi], h['a'][lo:hi], h['nxt'][lo:hi], h['rsum'][lo:hi], h['cnt'][lo:hi]
                tgt = r + k * np.where(nx >= 0, h['V'][np.maximum(nx, 0)], 0.0)
                np.add.at(h['S'], (c, aa), tgt)
                np.add.at(h['N'], (c, aa), k)
            h['Q'][sel] = _apply_mask(_shrink_layer(h['S'], h['N'], maps, cfg.kappa, cfg.kappa_coarse, sel, rs.lam_at(y),
                                                    getattr(cfg, 'support_rule', True)), bad)
        A, B = halves
        if policy_table is None:
            a_star_B = B['Q'][sel].argmax(axis=1)      # action chosen on B, valued on A
            a_star_A = A['Q'][sel].argmax(axis=1)
            if not getattr(cfg, 'double_q', True):     # ablation: plain max on each half
                a_star_A, a_star_B = a_star_B, a_star_A
            A['V'][sel] = A['Q'][sel, a_star_B]
            B['V'][sel] = B['Q'][sel, a_star_A]
        else:
            A['V'][sel] = A['Q'][sel, policy_table[sel]]
            B['V'][sel] = B['Q'][sel, policy_table[sel]]
    A, B = halves
    # smoothed passes: the backward sweep gives V for every age; from here on
    # the targets of ALL rows can be recomputed at once and the cell sums
    # smoothed along the age axis (a symmetric kernel needs both neighbours,
    # which a single backward sweep cannot provide). Iterate to a fixed point.
    if cfg.age_bw > 0 and cfg.n_passes > 0:
        for it in range(cfg.n_passes):
            V_old = np.stack([A['V'], B['V']])
            Qs = []
            for h in halves:
                S, N = _aggregate_targets(h, h['V'])
                Q, Nsm = _shrink_all(S, N, spec, maps, cfg.kappa, cfg.kappa_coarse, rs.lam, cfg.age_bw)
                h['Q'] = Q; h['Nsm'] = Nsm
            if policy_table is None:
                VA = A['Q'][np.arange(C), B['Q'].argmax(axis=1)]
                VB = B['Q'][np.arange(C), A['Q'].argmax(axis=1)]
            else:
                VA = A['Q'][np.arange(C), policy_table]
                VB = B['Q'][np.arange(C), policy_table]
            A['V'] = 0.5 * (A['V'] + VA); B['V'] = 0.5 * (B['V'] + VB)      # damped update
            delta = float(np.abs(np.stack([A['V'], B['V']]) - V_old).max())
            if verbose:
                print(f'  smoothed pass {it}: max |dV| {delta:.2e}', flush=True)
            if delta < cfg.tol:
                break
    Q = 0.5 * (A['Q'] + B['Q'])
    V = 0.5 * (A['V'] + B['V'])
    return QTable(spec, Q, A['N'] + B['N'], V)


# ---------------------------------------------------------------------------
# Policy persistence and summaries
# ---------------------------------------------------------------------------
def save_policy(path, table, qt: QTable, rs: RewardSpec, meta: dict = None):
    np.savez_compressed(path, table=table.astype(np.int8), Q=qt.Q.astype(np.float32), N=qt.N.astype(np.float32),
                        V=qt.V.astype(np.float32), spec=json.dumps(spec_kwargs(qt.spec)),
                        reward=json.dumps(asdict(rs)), meta=json.dumps(meta or {}))


def load_policy(path):
    z = np.load(path, allow_pickle=True)
    spec = ObsSpec(**json.loads(str(z['spec'])))
    return dict(table=z['table'].astype(np.int8), Q=z['Q'], N=z['N'], V=z['V'], spec=spec,
                reward=RewardSpec(**json.loads(str(z['reward']))), meta=json.loads(str(z['meta'])))


def next_screen_age(table, spec: ObsSpec, age, sex, last, n_colo, n_pos, worst, risk=0):
    """Deterministic roll-out of the table from a colonoscopy at `age` with the
    given finding/history: the next screening age, or None (never)."""
    for y in range(age + 1, AGE_MAX + 1):
        c = spec.encode(y, sex, min(y - age, spec.tau_cap), last, n_colo, n_pos, worst, risk)
        if table[c] == SCREEN:
            return y
    return None


def first_screen_age(table, spec: ObsSpec, sex, risk=0):
    for y in range(AGE_MIN, AGE_MAX + 1):
        if table[spec.encode(y, sex, TAU_NEVER, 0, 0, 0, 0, risk)] == SCREEN:
            return y
    return None


def describe_policy(table, spec: ObsSpec, risk=0) -> str:
    """Human-readable schedule: canonical paths of findings, as in a
    surveillance guideline."""
    lines = []
    for sex, sname in ((1, 'male'), (2, 'female')):
        f0 = first_screen_age(table, spec, sex, risk)
        lines.append(f'[{sname}] first colonoscopy at {f0}')
        if f0 is None:
            continue
        # interval after the first colonoscopy by finding
        for fnd in range(4):
            path = [f0]
            n_colo, n_pos, worst, last = 1, int(fnd != 0), fnd, fnd
            y = f0
            for _ in range(8):
                ny = next_screen_age(table, spec, y, sex, last, n_colo, n_pos, worst, risk)
                if ny is None:
                    break
                path.append(ny); y = ny
                n_colo += 1; last = 0          # subsequent findings assumed normal
            lines.append(f'   first finding = {FINDING_NAMES[fnd]:7s}, then normal: ' + ', '.join(str(p) for p in path)
                         + ('' if ny is not None else ' | stop'))
        # repeated adenoma path
        path = [f0]; y = f0; n_colo, n_pos, worst, last = 1, 1, 1, 1
        for _ in range(8):
            ny = next_screen_age(table, spec, y, sex, last, n_colo, n_pos, worst, risk)
            if ny is None:
                break
            path.append(ny); y = ny; n_colo += 1; n_pos += 1; last = 1
        lines.append(f'   adenoma at every colonoscopy:            ' + ', '.join(str(p) for p in path))
    return '\n'.join(lines)


def interval_table(table, spec: ObsSpec, risk=0):
    """dict (sex, last finding, n_pos bucket) -> {colonoscopy age: next age or None}."""
    out = {}
    for sex in (1, 2):
        for fnd in range(4):
            for npos in range(spec.n_pos_cap + 1):
                if fnd == 0 and npos == 0:
                    n_colo = 1
                else:
                    n_colo = max(1, npos)
                d = {}
                for y in range(AGE_MIN, AGE_MAX + 1):
                    d[y] = next_screen_age(table, spec, y, sex, fnd, n_colo, npos if fnd == 0 else max(1, npos), max(fnd, 1 if npos > 0 else 0), risk)
                out[(sex, fnd, npos)] = d
    return out


# ---------------------------------------------------------------------------
# Round-2 E2: baseline-anchored safe policy improvement (Pi_b-SPIBB, Laroche et al. 2019)
# ---------------------------------------------------------------------------
def fit_q_spibb(exp_a: Experience, exp_b: Experience, rs: RewardSpec, baseline, cfg: FQIConfig = FQIConfig(),
                n_support=1000.0, policy_only=False):
    """Double fitted-Q anchored on a baseline table pi_b.

    A cell is *supported* if, in BOTH person-halves, each action has at least `n_support` raw
    observations (with kappa = 1000 the shrinkage weight of the cell's own data is then >= 0.5).
    The improved policy deviates from pi_b only in supported cells where both halves prefer the
    other action (cross-fitted agreement); everywhere else it follows pi_b.  The backward sweep
    backs up the value of that constrained policy (V_A = Q_A(c, pi(c)), V_B likewise), so values
    of unsupported cells are those of the baseline action.  policy_only=True: pure policy
    evaluation of pi_b (one-step improvement uses its Q).
    Returns (table, QTable, diag)."""
    spec = exp_a.spec
    C = spec.n_cells
    maps = spec.coarse_maps()
    baseline = np.asarray(baseline, np.int64)
    pol = baseline.copy()
    halves = []
    for exp in (exp_a, exp_b):
        cell, a, nxt = exp.unpack()
        rsum = exp.reward_sum(rs, a); cnt = exp.count
        age = spec.age_of(cell)
        order = np.argsort(age, kind='stable')
        halves.append(dict(cell=cell[order], a=a[order], nxt=nxt[order], rsum=rsum[order], cnt=cnt[order],
                           age=age[order], S=np.zeros((C, N_ACTIONS)), N=np.zeros((C, N_ACTIONS)),
                           Q=np.zeros((C, N_ACTIONS)), V=np.zeros(C)))
        halves[-1]['bounds'] = np.searchsorted(halves[-1]['age'], np.arange(AGE_MIN, AGE_MAX + 2))
    for y in range(AGE_MAX, AGE_MIN - 1, -1):
        sel = spec.cells_of_age(y)
        bad = screen_forbidden(spec, sel, cfg)
        for h in halves:
            lo, hi = h['bounds'][y - AGE_MIN], h['bounds'][y - AGE_MIN + 1]
            if hi > lo:
                c, aa, nx, r, k = h['cell'][lo:hi], h['a'][lo:hi], h['nxt'][lo:hi], h['rsum'][lo:hi], h['cnt'][lo:hi]
                tgt = r + k * np.where(nx >= 0, h['V'][np.maximum(nx, 0)], 0.0)
                np.add.at(h['S'], (c, aa), tgt)
                np.add.at(h['N'], (c, aa), k)
            h['Q'][sel] = _apply_mask(_shrink_layer(h['S'], h['N'], maps, cfg.kappa, cfg.kappa_coarse, sel, rs.lam_at(y),
                                                    getattr(cfg, 'support_rule', True)), bad)
        A, B = halves
        if not policy_only:
            sup = (A['N'][sel].min(axis=1) >= n_support) & (B['N'][sel].min(axis=1) >= n_support)
            alt = 1 - baseline[sel]
            # Q = negative cost (higher is better), the convention of QTable.greedy()
            prefA = A['Q'][sel, alt] > A['Q'][sel, baseline[sel]]
            prefB = B['Q'][sel, alt] > B['Q'][sel, baseline[sel]]
            pol[sel] = np.where(sup & prefA & prefB & ~(bad & (alt == SCREEN)), alt, baseline[sel])
        A['V'][sel] = A['Q'][sel, pol[sel]]
        B['V'][sel] = B['Q'][sel, pol[sel]]
    A, B = halves
    occ = A['N'].sum(1) + B['N'].sum(1)
    w = occ / max(occ.sum(), 1.0)
    diag = {}
    for thr in (n_support, 250.0):
        s = (A['N'].min(axis=1) >= thr) & (B['N'].min(axis=1) >= thr)
        diag[f'supported_cells_{thr:g}'] = int(s.sum())
        diag[f'supported_occupancy_{thr:g}'] = float(w[s].sum())
    diag['changed_cells'] = int((pol != baseline).sum())
    diag['changed_occupancy'] = float(w[pol != baseline].sum())
    qt = QTable(spec, 0.5 * (A['Q'] + B['Q']), A['N'] + B['N'], 0.5 * (A['V'] + B['V']))
    return pol.astype(np.int8), qt, diag
