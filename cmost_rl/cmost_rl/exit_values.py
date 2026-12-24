"""Exit values: the expected CRC-death probability after a diagnosis.

Once a cancer is diagnosed the screening decision process ends; what remains
random is whether the person eventually dies OF the cancer, which in CMOST
depends only on the stage at diagnosis, the age at diagnosis and (through
competing mortality) sex -- never on the screening policy.  Replacing the
realised death (a rare Bernoulli that arrives years later) by its
conditional expectation

    c_dx(sex, age, stage) = w_inc + w_death * P(CRC death | sex, age, stage)

is an exact Rao-Blackwellisation: for EVERY policy the expected return is
unchanged, but the per-episode variance of the training signal drops by the
variance of the post-diagnosis survival lottery.  This is the first of the
variance-reduction devices that make the sparse-outcome problem tractable.

P(...) is estimated by pooling the diagnoses of ALL simulated arms (the
post-diagnosis survival does not depend on the arm), with 5-year age bands
smoothed across neighbouring bands, per sex and stage.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .common import RESULTS, DC_CRC, STAGE_CODES
from .env import EpisodeBatch

AGE_LO, AGE_HI = 40, 100
BAND = 5


def _band(age):
    return np.clip((np.asarray(age, int) - AGE_LO) // BAND, 0, (AGE_HI - AGE_LO) // BAND)


class ExitValues:
    """P_death[sex-1, age-40, stage-7] for age 40..100."""

    def __init__(self, table: np.ndarray, n_obs: int = 0):
        self.table = np.asarray(table, float)     # (2, 61, 4)
        self.n_obs = int(n_obs)

    def p_death(self, sex, age, stage):
        sex = np.asarray(sex, int) - 1
        age = np.clip(np.asarray(age, int), AGE_LO, AGE_HI) - AGE_LO
        st = np.clip(np.asarray(stage, int), 7, 10) - 7
        return self.table[sex, age, st]

    @staticmethod
    def estimate(batches, prior_strength: float = 20.0) -> 'ExitValues':
        nb = (AGE_HI - AGE_LO) // BAND + 1
        cnt = np.zeros((2, nb, 4)); died = np.zeros((2, nb, 4))
        n_obs = 0
        for b in batches:
            dxy = b['dx_year'].astype(int); st = b['dx_stage'].astype(int)
            m = (dxy >= AGE_LO)
            sex = b['sex'].astype(int)[m] - 1
            bd = _band(dxy[m]); stg = st[m] - 7
            d = (b['death_cause'].astype(int)[m] == DC_CRC).astype(float)
            np.add.at(cnt, (sex, bd, stg), 1.0)
            np.add.at(died, (sex, bd, stg), d)
            n_obs += int(m.sum())
        # stage-specific pooled prior (over sex and age), then shrink each band to it
        prior = died.sum(axis=(0, 1)) / np.maximum(cnt.sum(axis=(0, 1)), 1)
        p_band = (died + prior_strength * prior[None, None, :]) / (cnt + prior_strength)
        # linear interpolation between band centres -> per-age table
        centres = AGE_LO + BAND * np.arange(nb) + BAND / 2
        ages = np.arange(AGE_LO, AGE_HI + 1)
        table = np.zeros((2, len(ages), 4))
        for s in range(2):
            for k in range(4):
                table[s, :, k] = np.interp(ages, centres, p_band[s, :, k])
        return ExitValues(table, n_obs)

    def save(self, path):
        np.savez(path, table=self.table, n_obs=self.n_obs)

    @staticmethod
    def load(path) -> 'ExitValues':
        z = np.load(path)
        return ExitValues(z['table'], int(z['n_obs']))

    def summary(self) -> str:
        rows = []
        for k, name in enumerate(['I', 'II', 'III', 'IV']):
            rows.append(f'stage {name:3s}: ' + ' '.join(f'{a}:{self.table[0, a - AGE_LO, k]:.2f}/{self.table[1, a - AGE_LO, k]:.2f}'
                                                       for a in (45, 55, 65, 75, 85, 95)))
        return f'ExitValues (n_dx={self.n_obs}) P(CRC death | dx) male/female by age\n  ' + '\n  '.join(rows)


DEFAULT_PATH = os.path.join(RESULTS, 'exit_values.npz')


def estimate_from_tags(tags, n_total, chunk=25_000, base=None, offset=0, save_path=DEFAULT_PATH) -> ExitValues:
    from .env import load_arm, BASE_SEED_EVAL
    batches = [load_arm(t, n_total, chunk, base=base or BASE_SEED_EVAL, offset=offset) for t in tags]
    ev = ExitValues.estimate(batches)
    if save_path:
        ev.save(save_path)
    return ev
