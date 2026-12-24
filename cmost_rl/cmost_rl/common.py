"""Shared constants and paths."""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ENGINE_DIR = os.path.join(ROOT, 'cmost_rl', 'engine')
RESULTS = os.path.join(ROOT, 'results')
RUNS = os.path.join(RESULTS, 'runs')
POLICIES = os.path.join(RESULTS, 'policies')
for _d in (RESULTS, RUNS, POLICIES):
    os.makedirs(_d, exist_ok=True)
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

# ---------------------------------------------------------------------------
# Engine 18-state codes (NumberCrunching_policy._pomdp_state_idx)
#   0 Normal, 1-6 P1..P6 (most advanced polyp stage), 7-10 U1..U4 (undetected
#   cancer stage I-IV), 11-14 D1..D4 (diagnosed cancer), 15 Dead_CRC,
#   16 Dead_Comp (colonoscopy complication), 17 Dead_Other
# ---------------------------------------------------------------------------
E_NORMAL = 0
E_P = (1, 2, 3, 4, 5, 6)
E_U = (7, 8, 9, 10)
E_D = (11, 12, 13, 14)
E_DEAD_CRC, E_DEAD_COMP, E_DEAD_OTHER = 15, 16, 17
E_NAMES = ['N', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'U1', 'U2', 'U3', 'U4',
           'D1', 'D2', 'D3', 'D4', 'DeadCRC', 'DeadComp', 'DeadOther']

# actions of the annual decision process
WAIT, SCREEN = 0, 1
N_ACTIONS = 2

# colonoscopy findings (the "result of the last colonoscopy" state dimension)
#   normal   : nothing removed
#   adenoma  : 1-2 early (stage 1-4) polyps removed, no advanced polyp
#   multi    : >= 3 early polyps removed, no advanced polyp
#   advad    : >= 1 advanced (stage 5-6) polyp removed
F_NORMAL, F_ADENOMA, F_MULTI, F_ADVAD = 0, 1, 2, 3
N_FINDINGS = 4
FINDING_NAMES = ['normal', 'adenoma', 'multi', 'advad']

# decision window (annual decisions at q == 1 of ages AGE_MIN..AGE_MAX)
AGE_MIN, AGE_MAX = 40, 80
N_AGES = AGE_MAX - AGE_MIN + 1

# engine death causes
DC_OTHER, DC_CRC, DC_COMP = 1, 2, 3

# cancer stage codes used by the engine at diagnosis (7..10 = I..IV)
STAGE_CODES = (7, 8, 9, 10)


def finding_from_info(info: dict) -> int:
    """Engine colonoscopy info -> finding code (non-exit outcomes only)."""
    if info['adv_removed'] > 0:
        return F_ADVAD
    if info['early_removed'] >= 3:
        return F_MULTI
    if info['early_removed'] > 0:
        return F_ADENOMA
    return F_NORMAL


def finding_from_removed(early_removed, adv_removed):
    er = np.asarray(early_removed); ar = np.asarray(adv_removed)
    return np.where(ar > 0, F_ADVAD, np.where(er >= 3, F_MULTI, np.where(er > 0, F_ADENOMA, F_NORMAL))).astype(np.int8)
