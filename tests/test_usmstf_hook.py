"""Unit test of dp.hooks.USMSTF2020SurveillanceHook (no engine): feeds a
person a scripted sequence of colonoscopy findings and checks the ages at
which the hook orders a colonoscopy against the USMSTF-2020 table.

python tests/test_usmstf_hook.py
python -m pytest tests/test_usmstf_hook.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dp.common import SCREEN                                    # noqa: E402
from dp.hooks import USMSTF2020SurveillanceHook                 # noqa: E402


def _info(er=0, ar=0):
    return dict(early_removed=er, adv_removed=ar, cancer_detected=False, comp_death=False)


def _simulate(findings, **kw):
    """findings: {age: (early_removed, adv_removed)} at colonoscopies the hook
    orders; any other colonoscopy is normal. Returns [(age, kind)]."""
    h = USMSTF2020SurveillanceHook(1, **kw)
    out = []
    for y in range(40, 81):
        a = h.decide_one(0, y, s_true=0)
        if a == SCREEN:
            er, ar = findings.get(y, (0, 0))
            o = h.obs(a, 0, _info(er, ar))
            h.step_update(0, a, o, y)
            out.append((y, 'surv' if h._kind == 1 else 'screen'))
    return out


def test_normal_person_is_screened_45_to_75():
    assert _simulate({}) == [(45, 'screen'), (55, 'screen'), (65, 'screen'), (75, 'screen')]


def test_screening_only_variant_ignores_findings():
    assert _simulate({45: (0, 2)}, surveillance=False) == [(45, 'screen'), (55, 'screen'), (65, 'screen'), (75, 'screen')]


def test_one_or_two_small_adenomas_then_normal_returns_to_screening():
    # 1-2 small -> 7 y; normal -> back to the 10-year screening clock
    assert _simulate({45: (2, 0)}) == [(45, 'screen'), (52, 'surv'), (62, 'screen'), (72, 'screen')]
    assert _simulate({45: (2, 0)}, int_1_2=10) == [(45, 'screen'), (55, 'surv'), (65, 'screen'), (75, 'screen')]


def test_three_or_four_small_adenomas():
    assert _simulate({45: (3, 0)}) == [(45, 'screen'), (48, 'surv'), (58, 'screen'), (68, 'screen')]
    assert _simulate({45: (4, 0)}, int_3_4=5) == [(45, 'screen'), (50, 'surv'), (60, 'screen'), (70, 'screen')]


def test_advanced_adenoma_3y_then_5y_then_screening():
    # advanced -> 3 y; normal after high risk -> 5 y; normal again -> screening (10 y)
    assert _simulate({45: (0, 1)}) == [(45, 'screen'), (48, 'surv'), (53, 'surv'), (63, 'screen'), (73, 'screen')]
    # five small adenomas count as high risk too
    assert _simulate({45: (5, 0)})[:3] == [(45, 'screen'), (48, 'surv'), (53, 'surv')]


def test_small_adenomas_after_high_risk_earn_5y():
    assert _simulate({45: (0, 1), 48: (1, 0)}) == [(45, 'screen'), (48, 'surv'), (53, 'surv'), (63, 'screen'), (73, 'screen')]


def test_more_than_ten_adenomas_1y():
    assert _simulate({45: (11, 0)})[:2] == [(45, 'screen'), (46, 'surv')]


def test_surveillance_continues_past_75_until_age_max():
    # advanced at 75 -> 78 (surveillance), then 80 is the last decision year
    assert _simulate({75: (0, 1)}) == [(45, 'screen'), (55, 'screen'), (65, 'screen'), (75, 'screen'), (78, 'surv')]


def test_counters_split_screening_and_surveillance():
    h = USMSTF2020SurveillanceHook(1)
    for y in range(40, 81):
        if h.decide_one(0, y, s_true=0) == SCREEN:
            o = h.obs(SCREEN, 0, _info(0, 1 if y == 45 else 0))
            h.step_update(0, SCREEN, o, y)
    assert h.counters() == dict(n_screening_colos=3, n_surveillance_colos=2)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
