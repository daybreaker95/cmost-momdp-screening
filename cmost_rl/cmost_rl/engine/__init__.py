"""Vendored CMOST engine (Python port of Prakash et al. 2017, CMOST13 settings)
instrumented with a per-person, per-year policy hook (NumberCrunching_policy).

NumberCrunching_policy.py is byte-for-byte the reference port
(CMOST/python/NumberCrunching_100000.py) plus the hook / recorder arguments;
with no hook it is bit-identical to the reference on the same seed.
"""
