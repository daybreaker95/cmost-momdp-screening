"""Unit tests that need no engine run beyond a 300-person smoke chunk.

    python -m pytest tests -q
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from cmost_rl.obs import ObsSpec, TAU_NEVER
from cmost_rl.common import AGE_MIN, AGE_MAX, WAIT, SCREEN
from cmost_rl.transitions import build_rows, RewardSpec
from cmost_rl.exit_values import ExitValues
from cmost_rl.agents.tabular_fqi import (Experience, experience_from_rows, fit_q, fit_q_double, FQIConfig)
from cmost_rl import env


def test_encode_decode_roundtrip():
    spec = ObsSpec()
    rng = np.random.default_rng(0)
    age = rng.integers(AGE_MIN, AGE_MAX + 1, 1000)
    sex = rng.integers(1, 3, 1000)
    tau = rng.integers(0, spec.tau_cap + 1, 1000)
    last = rng.integers(0, 4, 1000)
    n_colo = rng.integers(0, spec.n_colo_cap + 1, 1000)
    n_pos = rng.integers(0, spec.n_pos_cap + 1, 1000)
    worst = rng.integers(0, 4, 1000)
    c = spec.encode(age, sex, tau, last, n_colo, n_pos, worst)
    assert c.max() < spec.n_cells and c.min() >= 0
    d = spec.decode(c)
    assert np.array_equal(d['age'], age) and np.array_equal(d['sex'], sex) and np.array_equal(d['tau'], tau)
    # `last` is forced to 0 when tau == NEVER
    assert np.array_equal(d['last'], np.where(tau == TAU_NEVER, 0, last))
    assert np.array_equal(spec.age_of(c), age)


def test_cells_of_age_contiguous_and_coarse_maps_nested():
    spec = ObsSpec()
    for y in (AGE_MIN, 57, AGE_MAX):
        cells = spec.cells_of_age(y)
        assert np.all(spec.age_of(cells) == y)
        assert len(cells) == spec.n_cells // (AGE_MAX - AGE_MIN + 1)
    maps = spec.coarse_maps()
    prev = np.arange(spec.n_cells)
    for npar, m in maps:
        assert m.max() < npar
        # nested: cells with the same finer parent share the coarser parent
        fine_to_coarse = {}
        for f, c in zip(prev, m):
            assert fine_to_coarse.setdefault(int(f), int(c)) == int(c)
        prev = m


@pytest.fixture(scope='module')
def smoke_batch():
    arm = {'kind': 'table', 'eps': 0.0, 'p_random': 1.0, 'k_max': 15, 'rand_age_lo': 40, 'rand_age_hi': 70}
    paths = env.run_arm(arm, 'test_smoke_rand', n_total=300, chunk=300, workers=1, verbose=False,
                        base=777, offset=0)
    return env.EpisodeBatch(paths)


def test_rows_consistency(smoke_batch):
    spec = ObsSpec()
    ev = ExitValues(np.full((2, 61, 4), 0.3))
    rs = RewardSpec(lam=0.002, w_inc=0.4)
    rows = build_rows(smoke_batch, spec, rs, ev)
    persons = np.unique(rows.person)
    # exactly one terminal row per person with decisions
    assert (rows.next < 0).sum() == len(persons)
    # ages strictly increase along a person's chain and next cell has age + 1
    ok = rows.next >= 0
    assert np.all(spec.age_of(rows.next[ok]) == rows.age[ok] + 1)
    # every colonoscopy in the log at ages 40-80 is a SCREEN row
    lz, ly = smoke_batch['log_z'], smoke_batch['log_y'].astype(int)
    m = (ly >= AGE_MIN) & (ly <= AGE_MAX)
    n_screen_rows = int((rows.action == SCREEN).sum())
    assert n_screen_rows == int(m.sum())
    # memory: tau == NEVER exactly until the first colonoscopy
    d = spec.decode(rows.cell)
    first = {}
    for z, y in zip(lz[m], ly[m]):
        first[z] = min(first.get(z, 999), y)
    for z in persons[:50]:
        mm = rows.person == z
        f = first.get(z, 999)
        assert np.all((d['tau'][mm] == TAU_NEVER) == (rows.age[mm] <= f))


def test_backup_identity(smoke_batch):
    """On-policy backward sweep (kappa = 0) reproduces the realised mean cost."""
    spec = ObsSpec()
    ev = ExitValues(np.full((2, 61, 4), 0.3))
    rs = RewardSpec(lam=0.002, w_inc=0.4)
    rows = build_rows(smoke_batch, spec, rs, ev)
    e = experience_from_rows(rows, spec, ev, smoke_batch)
    # the behaviour here is a random schedule, not a table -> use the
    # realised per-cell action as "policy": build a table from the data
    cell, a, _ = e.unpack()
    # rows with both actions in a cell exist rarely at n=300; use fit_q with
    # the max backup on a q10y-like fixed table instead
    ages = spec.age_of(np.arange(spec.n_cells))
    table = np.isin(ages, [50, 60, 70]).astype(np.int8)
    arm = {'kind': 'fixed', 'ages': [50, 60, 70]}
    paths = env.run_arm(arm, 'test_smoke_q10y', n_total=300, chunk=300, workers=1, verbose=False, base=777, offset=0)
    b = env.EpisodeBatch(paths)
    rows = build_rows(b, spec, rs, ev)
    e = experience_from_rows(rows, spec, ev, b)
    qt = fit_q(e, rs, FQIConfig(kappa=0.0, kappa_coarse=0.0), policy_table=table)
    persons = np.unique(rows.person)
    sexw = np.bincount(b['sex'][persons].astype(int) - 1, minlength=2) / len(persons)
    c40 = [spec.encode(AGE_MIN, s, TAU_NEVER, 0, 0, 0, 0) for s in (1, 2)]
    v = -(qt.V[c40] * sexw).sum()
    assert abs(v - rows.person_cost[persons].mean()) < 1e-9
    # the max backup on fixed-schedule-only data must stay in support: it
    # recovers the fixed schedule itself (no untried action can look better)
    qt2 = fit_q(e, rs, FQIConfig())
    tab = qt2.greedy()
    never = [spec.encode(y, s, TAU_NEVER, 0, 0, 0, 0) for y in range(AGE_MIN, 51) for s in (1, 2)]
    assert all(tab[c] == (1 if spec.age_of(c) == 50 else 0) for c in never)


def test_experience_merge_and_reward(smoke_batch):
    spec = ObsSpec()
    ev = ExitValues(np.full((2, 61, 4), 0.3))
    rows = build_rows(smoke_batch, spec, RewardSpec(), ev)
    half = np.arange(smoke_batch.n) % 2 == 0
    ea = experience_from_rows(rows, spec, ev, smoke_batch, person_mask=half)
    eb = experience_from_rows(rows, spec, ev, smoke_batch, person_mask=~half)
    e = Experience(spec); e.merge(ea); e.merge(eb)
    e2 = experience_from_rows(rows, spec, ev, smoke_batch)
    assert np.array_equal(e.key, e2.key) and np.allclose(e.count, e2.count) and np.allclose(e.sum_pdeath, e2.sum_pdeath)
    rs = RewardSpec(lam=0.003, w_inc=0.4)
    cell, a, nxt = e.unpack()
    total = e.reward_sum(rs, a).sum()
    rows2 = build_rows(smoke_batch, spec, rs, ev)
    assert abs(total - rows2.reward.sum()) < 1e-9
    qt = fit_q_double(ea, eb, rs, FQIConfig())
    assert qt.Q.shape == (spec.n_cells, 2) and np.isfinite(qt.V).all()


def test_crn_null_branch_identity():
    """Engine CRN + cloning: with a null alternative (same action as the
    policy) every clone must reproduce its original's future exactly."""
    from cmost_rl.smdp import SMDPPolicy
    from cmost_rl.pairs import extract_pairs
    arm = {'kind': 'smdp', 'policy': SMDPPolicy().to_dict(), 'p_branch': 1.0, 'null_branch': True}
    paths = env.run_arm(arm, 'test_crn_null_unit', n_total=400, chunk=400, workers=1, verbose=False,
                        base=4243, n_clone=400, crn=True)
    b = env.EpisodeBatch(paths)
    z2 = np.where(b['is_clone'])[0]; z = b['clone_of'][z2]
    assert len(z2) > 50
    for k in ('dx_year', 'dx_stage', 'death_time', 'death_cause', 'sex'):
        assert np.array_equal(b[k][z2], b[k][z]), k
    ev = ExitValues(np.full((2, 61, 4), 0.3))
    pairs = extract_pairs(b, RewardSpec(lam=0.003, w_inc=0.4), ev)
    assert np.all(pairs['delta'] == 0.0)


def test_clone_of_global_index_across_chunks():
    """clone_of is stored per chunk; EpisodeBatch must re-index it globally."""
    from cmost_rl.smdp import SMDPPolicy
    arm = {'kind': 'smdp', 'policy': SMDPPolicy().to_dict(), 'p_branch': 1.0, 'null_branch': True}
    paths = env.run_arm(arm, 'test_crn_null_2chunks', n_total=400, chunk=200, workers=1, verbose=False,
                        base=4244, n_clone=200, crn=True)
    b = env.EpisodeBatch(paths)
    z2 = np.where(b['is_clone'])[0]; z = b['clone_of'][z2]
    assert z2.min() >= 200 and (b.chunk_id[z2] == b.chunk_id[z]).all()
    for k in ('dx_year', 'death_time', 'sex'):
        assert np.array_equal(b[k][z2], b[k][z]), k


def test_budget_and_gap_constraints():
    """max_colo / min_gap: the hook never exceeds the budget or the minimum
    interval (exploration included), and the fitted table never schedules an
    infeasible SCREEN."""
    from cmost_rl.agents.tabular_fqi import screen_forbidden
    from cmost_rl.train import batch_experience
    spec = ObsSpec(n_colo_cap=3)
    arm = dict(kind='table', spec=dict(n_colo_cap=3), eps=0.5, p_random=0.5, k_max=6, p_stop=0.05,
               max_colo=2, min_gap=3)
    paths = env.run_arm(arm, 'test_budget_gap', n_total=400, chunk=400, workers=1, verbose=False, base=991, offset=0)
    b = env.EpisodeBatch(paths)
    assert b['n_policy_colo'].max() <= 2
    lz, ly = b['log_z'], b['log_y'].astype(int)
    for z in np.unique(lz):
        ys = np.sort(ly[lz == z])
        assert np.all(np.diff(ys) >= 3)
    ev = ExitValues(np.full((2, 61, 4), 0.3))
    (ea, eb), _ = batch_experience('test_budget_gap', paths, spec, ev, force=True)
    cfg = FQIConfig(max_colo=2, min_gap=3)
    qt = fit_q_double(ea, eb, RewardSpec(lam=0.001), cfg)
    tab = qt.greedy(cfg)
    bad = screen_forbidden(spec, np.arange(spec.n_cells), cfg)
    assert bad.any() and not np.any(tab[bad] == SCREEN)
