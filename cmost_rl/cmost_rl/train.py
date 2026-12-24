"""Growing-batch training loop (model-free, tabular fitted-Q).

iteration 0 : the whole training population follows RANDOM schedules
              (first colonoscopy ~ U{40..75}, intervals ~ U{1..k_max}) -> broad
              coverage of (age, tau, last finding, history) x action
iteration k : the current greedy table is deployed with SMDP-style
              epsilon-exploration (random next interval / stop at a fraction
              eps of the decision points) plus a p_random sub-population;
              every batch is turned into aggregated experience and merged into
              the pool; fitted-Q is re-solved on the whole pool; the greedy
              table is evaluated on the paired evaluation seeds.

The experience pool is lambda-free (sufficient statistics), so a lambda sweep
shares one pool and only re-solves the backward sweep per lambda.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from . import env
from .common import RESULTS, POLICIES, AGE_MIN, WAIT, SCREEN
from .exit_values import ExitValues, DEFAULT_PATH as EV_PATH
from .obs import ObsSpec, TAU_NEVER
from .transitions import RewardSpec, build_rows
from .agents.tabular_fqi import (Experience, experience_from_rows, fit_q, fit_q_double, FQIConfig, save_policy,
                                 describe_policy, spec_kwargs, first_screen_age)

EXP_DIR = os.path.join(RESULTS, 'experience')
os.makedirs(EXP_DIR, exist_ok=True)


def get_exit_values(n_base=200_000, chunk=25_000) -> ExitValues:
    if os.path.exists(EV_PATH):
        return ExitValues.load(EV_PATH)
    from .exit_values import estimate_from_tags
    tags = [t for t in ('none', 'q10y', 'q5y') if os.path.isdir(env.arm_dir(t))]
    print(f'[train] estimating exit values from {tags} (n={n_base})', flush=True)
    return estimate_from_tags(tags, n_base, chunk)


def batch_experience(tag, paths, spec: ObsSpec, ev: ExitValues, force=False, realised_death=False):
    """Experience of one batch, split into two person halves (A: even person
    index, B: odd) for the double-Q sweep; cached under results/experience/."""
    key = f"{tag}__{'-'.join(f'{k}{v}' for k, v in spec_kwargs(spec).items())}__ev{ev.n_obs}" + ('_noRB' if realised_death else '')
    pa, pb = (os.path.join(EXP_DIR, key + f'_{h}.npz') for h in ('A', 'B'))
    batch = env.EpisodeBatch(paths)
    if os.path.exists(pa) and os.path.exists(pb) and not force:
        ea, eb = Experience.load(pa), Experience.load(pb)
    else:
        rows = build_rows(batch, spec, RewardSpec(), ev)
        half = (np.arange(batch.n) % 2 == 0)
        ea = experience_from_rows(rows, spec, ev, batch, person_mask=half, realised_death=realised_death)
        eb = experience_from_rows(rows, spec, ev, batch, person_mask=~half, realised_death=realised_death)
        ea.save(pa); eb.save(pb)
    return (ea, eb), batch


def realised_cost(batch, rs: RewardSpec, ev: ExitValues, only_greedy=True, with_se=False):
    """Mean realised (Rao-Blackwellised) objective per person of a batch;
    with_se: also the chunk-level standard error of that mean."""
    spec = ObsSpec()
    rows = build_rows(batch, spec, rs, ev)
    m = ~rows.person_random if only_greedy else np.ones(len(rows.person_cost), bool)
    mean, colos = float(rows.person_cost[m].mean()), float(rows.person_colos[m].mean())
    if not with_se:
        return mean, colos
    cid = batch.chunk_id[m]
    per = np.array([rows.person_cost[m][cid == c].mean() for c in np.unique(cid)])
    se = float(per.std(ddof=1) / np.sqrt(len(per))) if len(per) > 1 else float('nan')
    return mean, colos, se


class Trainer:
    def __init__(self, name, rs: RewardSpec, spec: ObsSpec = None, cfg: FQIConfig = None,
                 n_train=200_000, n_eval=100_000, chunk=25_000, workers=8, k_max=25, p_stop=0.15,
                 eps_schedule=(0.25, 0.15, 0.1, 0.08, 0.06), p_random_schedule=(1.0, 0.2, 0.15, 0.1, 0.1),
                 pool: Experience = None, ev: ExitValues = None, seed_offset=0, verbose=True, eval_offset=0):
        self.name, self.rs = name, rs
        self.spec = spec or ObsSpec()
        self.cfg = cfg or FQIConfig()
        self.n_train, self.n_eval, self.chunk, self.workers = n_train, n_eval, chunk, workers
        self.k_max, self.p_stop = k_max, p_stop
        self.eps_schedule, self.p_random_schedule = eps_schedule, p_random_schedule
        self.ev = ev or get_exit_values()
        self.pool = pool if pool is not None else (Experience(self.spec), Experience(self.spec))
        self.seed_offset = seed_offset
        # eval_offset > 0: per-iteration evaluation on a validation seed stream disjoint from the
        # paired test seeds (BASE_SEED_EVAL + 1000 i), so iteration selection does not touch the test set
        self.eval_offset = int(eval_offset)
        self.realised_death = False   # ablation: train on realised CRC deaths (no Rao-Blackwellisation)
        self.verbose = verbose
        self.table = None
        self.qt = None
        self.history = []
        self.base_eval = None
        # convergence / stopping rule (see run())
        self.stop_change = 0.01      # occupancy-weighted fraction of cells whose action changed
        self.stop_gap_se = 2.0       # |predicted - realised| must be within this many SEs
        self.patience = 2            # iterations without improvement of the realised objective
        self.min_iter = 3

    # ------------------------------------------------------------------
    def _arm(self, it):
        eps = self.eps_schedule[min(it, len(self.eps_schedule) - 1)]
        pr = self.p_random_schedule[min(it, len(self.p_random_schedule) - 1)]
        arm = dict(kind='table', spec=spec_kwargs(self.spec), eps=float(eps), k_max=self.k_max, p_stop=self.p_stop,
                   p_random=float(pr), rand_age_lo=AGE_MIN, rand_age_hi=75, **self._constraints())
        if self.table is not None:
            arm['table'] = self.table.tolist() if False else self.table    # numpy array pickles to workers
        return arm

    def collect(self, it, tag=None):
        tag = tag or f'train_{self.name}_it{it}'
        arm = self._arm(it)
        t0 = time.time()
        paths = env.run_arm(arm, tag, self.n_train, self.chunk, workers=self.workers,
                            base=env.BASE_SEED_TRAIN, offset=self.seed_offset + 100_000 * it, verbose=self.verbose)
        (ea, eb), batch = batch_experience(tag, paths, self.spec, self.ev, realised_death=self.realised_death)
        self.pool[0].merge(ea); self.pool[1].merge(eb)
        cost, colos = realised_cost(batch, self.rs, self.ev, only_greedy=(it > 0))
        if self.verbose:
            print(f'[train {self.name}] it{it} collected {batch.n} persons in {time.time() - t0:.0f}s; '
                  f'pool: {len(self.pool[0]) + len(self.pool[1])} keys, {self.pool_persons} persons; '
                  f'realised cost (behaviour, non-random subpop) {cost:.5f}, colos {colos:.3f}', flush=True)
        return batch, cost, colos

    def _constraints(self):
        c = dict(getattr(self, 'extra_arm', {}) or {})   # scenario keys (e.g. risk_alpha) for every arm
        if getattr(self.cfg, 'max_colo', 0):
            c['max_colo'] = int(self.cfg.max_colo)
        if getattr(self.cfg, 'min_gap', 0):
            c['min_gap'] = int(self.cfg.min_gap)
        return c

    @property
    def pool_persons(self):
        return self.pool[0].n_persons + self.pool[1].n_persons

    def policy_change(self, prev_table):
        """Occupancy-weighted fraction of decisions whose greedy action changed
        between two tables (occupancy = visit counts in the experience pool)."""
        if prev_table is None:
            return float('nan')
        occ = self.qt.N.sum(axis=1)
        w = occ / max(occ.sum(), 1.0)
        return float((w * (prev_table != self.table)).sum())

    def fit(self):
        t0 = time.time()
        self.qt = fit_q_double(self.pool[0], self.pool[1], self.rs, self.cfg)
        self.table = self.qt.greedy(self.cfg)
        # on-policy (no max) backup of the greedy table on the same data
        qt_eval = fit_q_double(self.pool[0], self.pool[1], self.rs, self.cfg, policy_table=self.table)
        c40 = [self.spec.encode(AGE_MIN, s, TAU_NEVER, 0, 0, 0, 0) for s in (1, 2)]
        v_opt = [float(-self.qt.V[c]) for c in c40]
        v_pol = [float(-qt_eval.V[c]) for c in c40]
        if self.verbose:
            print(f'[train {self.name}] fit in {time.time() - t0:.0f}s: predicted cost at 40 (double-Q) m/f '
                  f'{v_opt[0]:.5f}/{v_opt[1]:.5f}; on-policy backup of the table {v_pol[0]:.5f}/{v_pol[1]:.5f}; '
                  f'screen cells {int(self.table.sum())}; first colonoscopy m/f '
                  f'{first_screen_age(self.table, self.spec, 1)}/{first_screen_age(self.table, self.spec, 2)}', flush=True)
        return v_opt, v_pol

    def evaluate(self, it, n=None):
        n = n or self.n_eval
        tag = f'eval_{self.name}_it{it}'
        arm = dict(kind='table', spec=spec_kwargs(self.spec), table=self.table, eps=0.0, p_random=0.0,
                   **self._constraints())
        paths = env.run_arm(arm, tag, n, self.chunk, workers=self.workers, verbose=False, offset=self.eval_offset)
        eb = env.EpisodeBatch(paths)
        r = env.aggregate(eb)
        r['realised_cost'], _, r['realised_cost_se'] = realised_cost(eb, self.rs, self.ev, only_greedy=False, with_se=True)
        # sex mix of the evaluated population -> population-weighted predicted cost
        sexw = np.bincount(eb['sex'].astype(int) - 1, minlength=2) / eb.n
        c40 = [self.spec.encode(AGE_MIN, s, TAU_NEVER, 0, 0, 0, 0) for s in (1, 2)]
        r['predicted_cost'] = float(-(self.qt.V[c40] * sexw).sum())
        r['optimism_gap'] = r['realised_cost'] - r['predicted_cost']
        if self.base_eval is None and self.eval_offset:
            xa = dict(getattr(self, 'extra_arm', {}) or {})
            ntag = f'none_off{self.eval_offset}' + ''.join(f'_{k}{v:g}' for k, v in sorted(xa.items()))
            self.base_eval = env.aggregate(env.EpisodeBatch(env.run_arm(dict(kind='none', **xa), ntag, n, self.chunk,
                                                                        workers=self.workers, verbose=False,
                                                                        offset=self.eval_offset)))
        if self.base_eval is None and not getattr(self, 'extra_arm', None) and os.path.isdir(env.arm_dir('none')):
            try:
                self.base_eval = env.aggregate(env.load_arm('none', n, self.chunk))
            except FileNotFoundError:
                self.base_eval = None
        if self.base_eval is not None:
            r.update(env.efficiency(r, self.base_eval))
        return r

    def save(self, it):
        path = os.path.join(POLICIES, f'{self.name}_it{it}.npz')
        save_policy(path, self.table, self.qt, self.rs, meta=dict(name=self.name, it=it, cfg=self.cfg.__dict__,
                                                                  pool_persons=self.pool_persons))
        return path

    def run(self, n_iter=5, eval_every=1, n_eval_final=None, auto_stop=True):
        """Growing-batch policy iteration with three convergence signals per
        iteration (all printed on the CONVERGENCE line and saved):

          policy_change : occupancy-weighted fraction of decisions whose greedy
                          action changed since the previous iteration (policy
                          stability)
          optimism_gap  : realised engine cost of the greedy table minus the
                          predicted cost at age 40 (critic calibration; a
                          positive gap = the value estimate is still optimistic)
          realised cost : the engine objective itself, with a chunk-level SE

        Stopping rule (auto_stop): after min_iter iterations, stop when the
        policy change is below stop_change, the optimism gap is within
        stop_gap_se standard errors, and the realised cost has not improved for
        `patience` iterations.  The best iteration (lowest realised cost on the
        paired evaluation seeds) is recorded in history[-1]['best_it'].
        """
        prev_table = None
        best_it, best_cost = None, float('inf')
        stall = 0
        for it in range(n_iter):
            batch, cost, colos = self.collect(it)
            v_opt, v_pol = self.fit()
            change = self.policy_change(prev_table)
            prev_table = self.table.copy()
            path = self.save(it)
            rec = dict(it=it, realised_cost_behaviour=cost, realised_colos_behaviour=colos, v_opt=v_opt, v_pol=v_pol,
                       policy_change=change, pool_keys=len(self.pool[0]) + len(self.pool[1]),
                       pool_persons=self.pool_persons, policy=path)
            stop = False
            if eval_every and (it % eval_every == 0 or it == n_iter - 1):
                r = self.evaluate(it, n=(n_eval_final if it == n_iter - 1 and n_eval_final else None))
                rec['eval'] = r
                if self.verbose:
                    print(f'[train {self.name}] it{it} ENGINE eval n={r["n"]}: colos {r["colos_per_person"]:.3f}, '
                          f'CRC deaths/100k {r["crc_death_per_100k"]:.1f} ({r["crc_death_se"]:.1f}), '
                          f'dx/100k {r["incidence_per_100k"]:.1f}, realised cost {r["realised_cost"]:.5f}'
                          + (f', deaths averted/1000c {r["deaths_averted_per_1000_colos"]:.2f}, '
                             f'dx averted/1000c {r["cases_averted_per_1000_colos"]:.2f}' if 'deaths_averted_per_1000_colos' in r else ''),
                          flush=True)
                    print(f'[train {self.name}] CONVERGENCE it{it}: predicted {r["predicted_cost"]:.5f} | realised '
                          f'{r["realised_cost"]:.5f} +- {r["realised_cost_se"]:.5f} | optimism gap {r["optimism_gap"]:+.5f} '
                          f'({r["optimism_gap"] / r["realised_cost_se"] if r["realised_cost_se"] > 0 else float("nan"):+.1f} SE) | '
                          f'policy change {100 * change:.2f}% of occupancy', flush=True)
                if r['realised_cost'] < best_cost - r['realised_cost_se']:
                    best_cost, best_it, stall = r['realised_cost'], it, 0
                else:
                    stall += 1
                converged = (it + 1 >= self.min_iter and change == change and change < self.stop_change
                             and abs(r['optimism_gap']) < self.stop_gap_se * r['realised_cost_se'])
                stop = auto_stop and converged and stall >= self.patience
                rec['converged'] = bool(converged)
            rec['best_it'] = best_it
            self.history.append(rec)
            if self.verbose:
                print(describe_policy(self.table, self.spec), flush=True)
            with open(os.path.join(RESULTS, f'train_{self.name}.json'), 'w') as f:
                json.dump(dict(name=self.name, reward=self.rs.__dict__, spec=spec_kwargs(self.spec),
                               cfg=self.cfg.__dict__, history=self.history), f, indent=1, default=float)
            if stop:
                if self.verbose:
                    print(f'[train {self.name}] stopping rule met at it{it} (best it{best_it})', flush=True)
                break
        return self.history
