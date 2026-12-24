"""dp -- dynamic-programming colonoscopy policy pipeline grounded in the real
CMOST engine (see README.md).

Modules
-------
engine_runner   chunked, paired-seed, parallel runs of cmost_engine/NumberCrunching_policy
hooks           engine policy hooks (fixed schedules, recording hooks, belief-policy hook)
run_cohorts     the estimation cohorts (never screened; randomised colonoscopy exposure)
estimate_kernels WAIT, SCREEN and exit kernels and the initial belief, from those cohorts
model           reduced finite-horizon POMDP with deaths / incidence / life-year objectives
solver          point-based value iteration on reachable beliefs + exact in-model evaluation
fixed_search    exhaustive in-model search over fixed schedules
sweep           lambda sweep -> in-model efficiency frontier
evaluate        real-engine evaluation of arms with paired CIs
The remaining modules are the analyses of the paper; README.md maps them to its tables and figures.
"""
