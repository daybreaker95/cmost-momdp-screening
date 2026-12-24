"""Paired-rollout policy iteration for the interval (SMDP) policy.

iteration k:
  1. simulate the training population under the current policy pi_k with
     counterfactual branching (common random numbers): every original may be
     cloned once at one of its interval decisions with an alternative next
     colonoscopy age
  2. paired advantages delta = G(alternative) - G(policy) per class and
     alternative -> policy improvement: a class adopts the best alternative
     whose paired mean is significantly negative (pairs.improve)
  3. evaluate pi_k on the paired evaluation seeds in the plain engine (the
     same engine and seeds as every comparator), record deaths / diagnoses /
     colonoscopies and the realised objective

Convergence is explicit: the iteration stops when no class has a
significant improvement left (the policy is a fixed point of one-step
interval deviations at the chosen significance), or after n_iter.  The
estimated gain of the accepted changes (sum of paired means weighted by
branch occupancy) is printed next to the realised change of the next
evaluation, so the critic's calibration is visible every iteration.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from . import env
from .common import RESULTS, POLICIES
from .exit_values import ExitValues
from .pairs import extract_pairs, improve, coverage_report, concat_pairs, filter_current
from .smdp import SMDPPolicy
from .train import get_exit_values, realised_cost
from .transitions import RewardSpec


class SMDPTrainer:
    def __init__(self, name, rs: RewardSpec, policy: SMDPPolicy = None, n_train=200_000, n_eval=100_000,
                 chunk=25_000, workers=8, p_branch=0.7, z_thresh=2.0, n_min=30, ev: ExitValues = None,
                 seed_offset=0, verbose=True, steps=(4, 2, 2, 1, 1), keep_iters=3, eval_offset=0, crn=True):
        self.name, self.rs = name, rs
        self.policy = policy or SMDPPolicy()
        self.n_train, self.n_eval, self.chunk, self.workers = n_train, n_eval, chunk, workers
        self.p_branch, self.z_thresh, self.n_min = p_branch, z_thresh, n_min
        self.steps, self.keep_iters = tuple(steps), int(keep_iters)
        self.pair_store = []          # (it, pairs) of recent iterations; pooled where the class action is unchanged
        self.ev = ev or get_exit_values()
        self.seed_offset = seed_offset
        self.eval_offset = int(eval_offset)   # >0: evaluate on validation seeds disjoint from the paired test seeds
        self.crn = bool(crn)                  # False: ablation -- clones draw fresh random numbers (unpaired)
        self.verbose = verbose
        self.history = []
        self.base_eval = None

    def evaluate(self, it, n=None):
        n = n or self.n_eval
        tag = f'eval_{self.name}_it{it}'
        arm = dict(kind='smdp', policy=self.policy.to_dict(), p_branch=0.0)
        paths = env.run_arm(arm, tag, n, self.chunk, workers=self.workers, verbose=False, offset=self.eval_offset)
        eb = env.EpisodeBatch(paths)
        r = env.aggregate(eb)
        r['realised_cost'], _, r['realised_cost_se'] = realised_cost(eb, self.rs, self.ev, only_greedy=False, with_se=True)
        if self.base_eval is None and self.eval_offset:
            self.base_eval = env.aggregate(env.EpisodeBatch(env.run_arm(
                dict(kind='none'), f'none_off{self.eval_offset}', n, self.chunk, workers=self.workers, verbose=False,
                offset=self.eval_offset)))
        if self.base_eval is None and os.path.isdir(env.arm_dir('none')):
            try:
                self.base_eval = env.aggregate(env.load_arm('none', n, self.chunk))
            except FileNotFoundError:
                self.base_eval = None
        if self.base_eval is not None:
            r.update(env.efficiency(r, self.base_eval))
        return r

    def collect(self, it):
        tag = f'train_{self.name}_it{it}'
        step = self.steps[min(it, len(self.steps) - 1)]
        arm = dict(kind='smdp', policy=self.policy.to_dict(), p_branch=self.p_branch, step=int(step))
        t0 = time.time()
        paths = env.run_arm(arm, tag, self.n_train, self.chunk, workers=self.workers, base=env.BASE_SEED_TRAIN,
                            offset=self.seed_offset + 100_000 * it, verbose=self.verbose, n_clone=self.chunk, crn=self.crn)
        batch = env.EpisodeBatch(paths)
        pairs = extract_pairs(batch, self.rs, self.ev)
        pairs['k_at'] = np.array([self.policy.k_of_class(int(c)) for c in pairs['cls']], np.int64)
        self.pair_store.append((it, pairs))
        self.pair_store = self.pair_store[-self.keep_iters:]
        pooled = concat_pairs([p for _, p in self.pair_store])
        pairs = filter_current(pooled, self.policy)
        if self.verbose:
            print(f'[smdp {self.name}] it{it} collected {batch.summaries[0]["n"] * len(batch.summaries)} originals + '
                  f'{int(batch["is_clone"].sum())} clones in {time.time() - t0:.0f}s', flush=True)
            print(coverage_report(pairs, top=8), flush=True)
        return batch, pairs

    def save(self, it, extra=None):
        path = os.path.join(POLICIES, f'{self.name}_it{it}.json')
        self.policy.save(path, meta=dict(name=self.name, it=it, reward=self.rs.__dict__, **(extra or {})))
        return path

    def run(self, n_iter=8, n_eval_final=None, min_iter=2):
        prev_gain = None
        for it in range(n_iter):
            r = self.evaluate(it, n=None)
            path = self.save(it, extra=dict(eval=r))
            rec = dict(it=it, eval=r, policy=path, est_gain_prev=prev_gain)
            if self.verbose:
                print(f'[smdp {self.name}] it{it} ENGINE eval n={r["n"]}: colos {r["colos_per_person"]:.3f}, CRC deaths/100k '
                      f'{r["crc_death_per_100k"]:.1f} ({r["crc_death_se"]:.1f}), dx/100k {r["incidence_per_100k"]:.1f}, '
                      f'realised cost {r["realised_cost"]:.5f} +- {r["realised_cost_se"]:.5f}'
                      + (f', deaths averted/1000c {r["deaths_averted_per_1000_colos"]:.2f}, dx averted/1000c '
                         f'{r["cases_averted_per_1000_colos"]:.2f}' if 'deaths_averted_per_1000_colos' in r else '')
                      + (f' | predicted change from previous step {prev_gain:+.5f}' if prev_gain is not None else ''), flush=True)
                print(self.policy.schedule_paths(), flush=True)
            batch, pairs = self.collect(it)
            new, changes, gain = improve(self.policy, pairs, z_thresh=self.z_thresh, n_min=self.n_min, verbose=self.verbose)
            rec.update(n_changes=len(changes), changes=changes, est_gain=gain, n_pairs=int(len(pairs['delta'])))
            self.history.append(rec)
            with open(os.path.join(RESULTS, f'train_smdp_{self.name}.json'), 'w') as f:
                json.dump(dict(name=self.name, reward=self.rs.__dict__, history=self.history,
                               policy=self.policy.to_dict()), f, indent=1, default=float)
            if self.verbose:
                print(f'[smdp {self.name}] it{it}: {len(changes)} class changes, estimated gain per person {gain:+.5f}', flush=True)
            if not changes and it + 1 >= min_iter:
                if self.verbose:
                    print(f'[smdp {self.name}] converged: no significant one-step improvement left (it{it})', flush=True)
                break
            self.policy = new
            prev_gain = gain
        # final evaluation of the last policy (if it changed after the last eval)
        it = len(self.history)
        r = self.evaluate(it, n=n_eval_final)
        path = self.save(it, extra=dict(eval=r, final=True))
        self.history.append(dict(it=it, eval=r, policy=path, final=True))
        if self.verbose:
            print(f'[smdp {self.name}] FINAL it{it} n={r["n"]}: colos {r["colos_per_person"]:.3f}, deaths/100k '
                  f'{r["crc_death_per_100k"]:.1f} ({r["crc_death_se"]:.1f}), dx/100k {r["incidence_per_100k"]:.1f}, '
                  f'realised cost {r["realised_cost"]:.5f}', flush=True)
            print(self.policy.describe(), flush=True)
            print(self.policy.schedule_paths(), flush=True)
        with open(os.path.join(RESULTS, f'train_smdp_{self.name}.json'), 'w') as f:
            json.dump(dict(name=self.name, reward=self.rs.__dict__, history=self.history,
                           policy=self.policy.to_dict()), f, indent=1, default=float)
        return self.history
