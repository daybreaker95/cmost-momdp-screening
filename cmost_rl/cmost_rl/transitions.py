"""Reconstruct the annual decision process from an EpisodeBatch.

For every person and every decision age y (AGE_MIN..AGE_MAX) at which the
engine actually asked the hook for a decision while the person was alive and
undiagnosed, one row:

    cell      observed-state index (ObsSpec) at the decision
    action    0 WAIT / 1 SCREEN (what the behaviour policy did)
    reward    -lam * action  - exit cost  (see below)
    next      cell index at y+1, or -1 if the decision process ended
    strue     engine 18-state at the decision (privileged; diagnostics only)
    person    person index

Exit cost (charged on the LAST decision row of the person):
    diagnosis at/after the last decision (screen-detected, symptomatic, or
    after age AGE_MAX under natural history):
        w_inc + w_death * P(CRC death | sex, age at dx, stage at dx)
    colonoscopy-complication death:  w_comp
    other-cause death / alive at 100 without diagnosis: 0

Because the observed state contains the age, the row graph is a DAG (age
strictly increases), so fitted-Q / value backups can be done in ONE backward
sweep over ages -- no bootstrapping instability, no target network.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import (AGE_MIN, AGE_MAX, N_AGES, E_D, F_NORMAL, DC_CRC, DC_COMP, DC_OTHER, WAIT, SCREEN)
from .env import EpisodeBatch
from .exit_values import ExitValues
from .obs import ObsSpec, TAU_NEVER


@dataclass
class RewardSpec:
    lam: float = 0.0            # cost per colonoscopy (in units of the outcome weights)
    w_death: float = 1.0        # weight of an (expected) CRC death
    w_inc: float = 0.0          # weight of a CRC diagnosis
    w_comp: float = 1.0         # weight of a colonoscopy-complication death
    disc: float = 0.0           # NMB variant: annual discount rate of the colonoscopy cost (to age 40)

    def exit_cost(self, ev: ExitValues, sex, age, stage):
        return self.w_inc + self.w_death * ev.p_death(sex, age, stage)

    def lam_at(self, age):
        """Cost of one colonoscopy at decision age `age` (discounted to age 40 when disc > 0)."""
        if not self.disc:
            return self.lam
        return self.lam * (1.0 + self.disc) ** -(np.asarray(age, float) + 0.5 - 40.0)


def comp_value(ev, sex, age):
    """Value of a complication death: 1 (death count) or, for NMB exit values, the
    discounted life expectancy lost at that age."""
    f = getattr(ev, 'comp_value', None)
    return np.ones(np.shape(sex)) if f is None else f(sex, age)


@dataclass
class Rows:
    cell: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    next: np.ndarray
    strue: np.ndarray
    person: np.ndarray
    age: np.ndarray
    # per-person summaries (index = person)
    person_cost: np.ndarray      # total realised (Rao-Blackwellised) cost per person
    person_colos: np.ndarray
    person_random: np.ndarray    # behaviour sub-population flag (random schedule)

    def __len__(self):
        return len(self.cell)

    def subset(self, m):
        return Rows(self.cell[m], self.action[m], self.reward[m], self.next[m], self.strue[m], self.person[m],
                    self.age[m], self.person_cost, self.person_colos, self.person_random)


def observed_memory(batch: EpisodeBatch, spec: ObsSpec):
    """Per person and decision age: tau code, last finding, n_colo, n_pos,
    worst -- all BEFORE the decision at that age (i.e. what the agent knows
    when deciding). Arrays of shape (N_AGES, n)."""
    n = batch.n
    lz, ly, lo = batch['log_z'], batch['log_y'].astype(int), batch['log_o'].astype(int)
    # colonoscopy outcome per (age, person): -2 none, -1 exit, 0..3 finding
    scr = np.full((N_AGES + 1, n), -2, dtype=np.int8)
    ok = (ly >= AGE_MIN) & (ly <= AGE_MAX)
    scr[ly[ok] - AGE_MIN, lz[ok]] = lo[ok]
    tau = np.zeros((N_AGES, n), dtype=np.int16)
    last = np.zeros((N_AGES, n), dtype=np.int8)
    n_colo = np.zeros((N_AGES, n), dtype=np.int16)
    n_pos = np.zeros((N_AGES, n), dtype=np.int16)
    worst = np.zeros((N_AGES, n), dtype=np.int8)
    last_year = np.full(n, -1000, dtype=np.int32)
    last_o = np.zeros(n, dtype=np.int8)
    nc = np.zeros(n, dtype=np.int16); npos = np.zeros(n, dtype=np.int16); wo = np.zeros(n, dtype=np.int8)
    for iy, y in enumerate(range(AGE_MIN, AGE_MAX + 1)):
        has = last_year > -1000
        tau[iy] = np.where(has, np.minimum(y - last_year, spec.tau_cap), TAU_NEVER)
        last[iy] = last_o; n_colo[iy] = nc; n_pos[iy] = npos; worst[iy] = wo
        s = scr[iy]
        sc = s >= 0                      # a non-exit colonoscopy at this age updates the memory for y+1
        last_year[sc] = y
        last_o[sc] = s[sc]
        nc[sc] += 1
        npos[sc & (s != F_NORMAL)] += 1
        wo[sc] = np.maximum(wo[sc], s[sc])
    return tau, last, n_colo, n_pos, worst


def build_rows(batch: EpisodeBatch, spec: ObsSpec, rs: RewardSpec, ev: ExitValues) -> Rows:
    n = batch.n
    act = batch['act'].astype(np.int8)            # (N_AGES, n), -1 = no decision
    dst = batch['dstate'].astype(np.int8)
    sex = batch['sex'].astype(int)
    dxy = batch['dx_year'].astype(int); dxs = batch['dx_stage'].astype(int)
    dcause = batch['death_cause'].astype(int)
    risk_class = batch['risk_class'].astype(int) if 'risk_class' in batch else np.zeros(n, int)
    tau, last, n_colo, n_pos, worst = observed_memory(batch, spec)

    # a "real" decision: the engine asked AND the person was not yet diagnosed
    real = (act >= 0) & ~np.isin(dst, E_D)
    # rows are consecutive from the first real decision; the last real decision
    # of a person is the last True in its column
    ages = np.arange(AGE_MIN, AGE_MAX + 1)[:, None]
    last_age = np.where(real, ages, -1).max(axis=0)          # -1: never decided
    has_next = np.zeros_like(real)
    has_next[:-1] = real[1:]
    # exit cost per person, charged on the last decision row
    dx_after = (last_age >= 0) & (dxy > 0) & (dxy >= last_age)
    c_exit = np.zeros(n)
    c_exit[dx_after] = rs.exit_cost(ev, sex[dx_after], dxy[dx_after], dxs[dx_after])
    mc = (last_age >= 0) & (dcause == DC_COMP)
    c_exit[mc] += rs.w_comp * comp_value(ev, sex[mc], last_age[mc])

    iy, iz = np.nonzero(real)
    age_r = iy + AGE_MIN
    cell = spec.encode(age_r, sex[iz], tau[iy, iz], last[iy, iz], n_colo[iy, iz], n_pos[iy, iz], worst[iy, iz], risk_class[iz])
    a = act[iy, iz].astype(np.int8)
    lam_r = rs.lam_at(age_r)
    reward = -lam_r * a.astype(float)
    is_last = (age_r == last_age[iz])
    reward[is_last] -= c_exit[iz[is_last]]
    nxt = np.full(len(iy), -1, dtype=np.int64)
    hn = has_next[iy, iz]
    jy = iy[hn] + 1; jz = iz[hn]
    nxt[hn] = spec.encode(jy + AGE_MIN, sex[jz], tau[jy, jz], last[jy, jz], n_colo[jy, jz], n_pos[jy, jz], worst[jy, jz], risk_class[jz])
    # sanity: a row with a next must not be the person's last row and vice versa
    assert not np.any(hn & is_last) and np.all(hn | is_last), 'row chain inconsistent'

    person_colos = (act == SCREEN).sum(axis=0).astype(np.int16)
    if rs.disc:
        person_cost = c_exit + (rs.lam_at(np.arange(AGE_MIN, AGE_MAX + 1))[:, None] * (act == SCREEN)).sum(axis=0)
    else:
        person_cost = c_exit + rs.lam * person_colos
    person_random = batch['mode_random'].astype(bool) if 'mode_random' in batch else np.zeros(n, bool)
    return Rows(cell.astype(np.int64), a, reward, nxt, dst[iy, iz], iz.astype(np.int32), age_r.astype(np.int16),
                person_cost, person_colos, person_random)


def concat_rows(list_of_rows):
    """Concatenate Rows from several batches (persons re-indexed)."""
    off = 0
    parts = []
    for r in list_of_rows:
        parts.append(Rows(r.cell, r.action, r.reward, r.next, r.strue, r.person + off, r.age,
                          r.person_cost, r.person_colos, r.person_random))
        off += len(r.person_cost)
    cat = lambda k: np.concatenate([getattr(p, k) for p in parts])
    return Rows(cat('cell'), cat('action'), cat('reward'), cat('next'), cat('strue'), cat('person'), cat('age'),
                cat('person_cost'), cat('person_colos'), cat('person_random'))
