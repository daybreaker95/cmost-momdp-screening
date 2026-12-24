# Simulator-grounded partially observable planning for adaptive colonoscopy screening

Code and results for the paper

> Lee T, Choi I, Shim J, Park SH. *Simulator-grounded partially observable planning for adaptive
> colonoscopy screening: closed-loop validation against optimised fixed schedules and model-free
> reinforcement learning.* Manuscript.

The CMOST colorectal-cancer microsimulation is instrumented with a policy hook; the kernels of a
mixed-observability Markov decision process (MOMDP) are estimated from 4,000,000 simulated lives;
the MOMDP is solved by point-based value iteration; and the solved policies are run inside the
simulator on 1,000,000 held-out simulated persons, against fixed schedules, the current US programme
and model-free learners. All persons are simulated; there are no patient data.

## Contents

| Path | What it is |
|---|---|
| `cmost_engine/` | Python port of CMOST (CMOST13 settings). `NumberCrunching_100000.py` is the un-instrumented port, `NumberCrunching_policy.py` the same engine with state recorders and the policy hook, `engine_params.py` prepares the inputs |
| `dp/` | Kernel estimation, the MOMDP and its solver, engine evaluation, and every analysis of the paper |
| `cmost_rl/` | The model-free learners: package, training scripts, final policies (`results/policies`), refits of Table S20 (`results/policies_e1d`) and learning curves (`results/first_reported`) |
| `results/dp/` | The estimated kernels (`kernels_c6b.npz`) and the result files behind the paper's tables and figures |
| `figures/make_figures.py` | Draws Figures 2–5 and S1–S4 from `results/dp/` |
| `tests/` | Checks described below |

Not stored, because of their size: per-chunk engine output (`results/dp/runs/`) and solved α-vector
sets (`results/dp/policies/`). The commands under "Full reproduction" write them.

## Installation

Python 3.12 was used.

    pip install -r requirements.txt pytest

Run every command from the repository root.

## Quick checks (a few minutes)

    python -m pytest                      # printed numbers against results/dp; instrumented engine against the plain port
    python -m pytest cmost_rl/tests       # separate call: both engines define a module of the same name
    python figures/make_figures.py        # figures/output/*.pdf

* `tests/test_paper_numbers.py` compares the values printed in Tables 2, 3, 5A and S28, a selection
  of Table 4, and the ranges quoted in the abstract with the stored result files.
* `tests/test_engine_hook_regression.py` shows that the instrumentation changes nothing: without a
  policy the instrumented engine gives the same output as the un-instrumented port, bit for bit.
* `tests/test_usmstf_hook.py` checks the USMSTF-2020 surveillance rule on scripted findings.

One engine arm can be re-simulated on a part of the evaluation persons, for example 50,000 of them
(about 3 minutes on one core):

    python -c "from dp.engine_runner import run_arm, aggregate; p = run_arm({'kind': 'fixed', 'ages': [50, 60, 70]}, 'q10y', 50_000, workers=1); print(aggregate(p))"

## Where each table and figure comes from

Files are in `results/dp/`; modules are run as `python -m dp.<module>`.

| Paper | Module | Result file |
|---|---|---|
| Table 1A, Figure 2 | `validate` | `validation.json` |
| Table 1B | `ablate` | `ablation.json` |
| Table 2, Tables S5, S11, S17 | `paired_tables` | `paired_tables.{json,md}` |
| Table 3 | `paired_tables`; `age75_arms` for the common age rule | `paired_tables.*`, `eval_age75_us_n1000000.*` |
| Table 4, Tables S20, S22, Figure 4A | `learner_comparison` | `learner_comparison.{json,md}` |
| Table 5A | `perturbed_engines` | `eval_perturbed_n1000000.*` |
| Table 5B, Tables S18, S23 | `extra_tables` | `extra_tables.md`, `extra_*.json` |
| Table 6, Table S4, Figure 5 | `run_pipeline --steps report` | `report_c6b.md`, section "Policy structure" |
| Figure 3, Figure S3 | `run_pipeline`, `surveillance_arms` | `eval_grid_c6b_*`, `eval_headline_c6b_*`, `eval_surveillance_*` |
| Figure 4B | `cmost_rl/experiments/e1b_…`, `e1c_…` | `cmost_rl/results/first_reported/` |
| Table S1 | `risk_classes` | `risk_classes.json` |
| Tables S2, S3 | `surveillance_arms` | `eval_surveillance_n1000000.*`, `eval_surveillance_us_n1000000.*` |
| Tables S6, S7, Figure S1 | `run_riskscore`, `score_frontier`, `score_fixed` | `riskscore_calibration.json`, `score_frontier.json`, `eval_scorefixed_0.60_n1000000.json` |
| Table S8, Figure S2 | `run_adherence` | `eval_adherence_c6b_n200000.json` |
| Table S9 | `gap_table` | `fib_gaps.*` |
| Table S10 | `kernel_support` | `kernel_support.*` |
| Table S12 | `dx_age_decomposition` | `dx_age_decomposition_n1000000.*` |
| Table S13 | `robustness`, `robustness_extension` | `robustness_solver.*`, `extra_robustness_*` |
| Table S14 | `tau_sensitivity` | `tau_sensitivity.*` |
| Table S15 | `run_riskscore`, `report_riskscore`, `extra_tables` | `eval_riskscore_n1000000.json`, `report_riskscore_n1000000.md` |
| Table S16, Figure S4 | `ablation_closed_loop` | `eval_ablation_closed_loop_n1000000.*` |
| Table S19 | `attendance_mnar` | `eval_attendance_mnar_n400000.*` |
| Table S24 | `fixed_candidates` | `eval_fixed_candidates_n1000000.*` |
| Tables S25–S27 | `clinical_checks` | `clinical_checks_*` |

Figure 1 is a schematic. Table S21 lists run times, which depend on the machine. The ages of
Figure 5 are typed into the figure script; the "Policy structure" section lists them.

## Full reproduction

The evaluation takes about a day with 6 worker processes, and the learners about 7 hours more. Every
engine chunk is cached, so an interrupted command continues where it stopped.

**Seeds.** Estimation cohorts use chunk seeds 20260823 + 1000 *i* (and + 500), evaluation arms
20261600 + 1000 *i*, 50,000 persons per chunk (`dp/engine_runner.py`). No evaluated person
contributed to the kernels, and all arms are simulated on the same persons.

**Kernels.** `results/dp/kernels_c6b.npz` is the file all reported policies were solved on; start
from it to reproduce them. Cohorts simulated anew with this code give close but not identical
kernels: that re-estimation is the "proposed, re-estimated" abstraction of Tables 1B and S16. The
cohorts themselves are needed for Tables 1B, S1, S14 and S16:

    python -m dp.run_cohorts --nh-n 2000000 --screen-n 1000000 --workers 6
    python -m dp.estimate_kernels --tag new --cuts 0.5 0.8 0.95 0.965 0.98      # writes kernels_new.npz

**Main results.**

    python -m dp.run_pipeline --tag c6b --cuts 0.5 0.8 0.95 0.965 0.98 --steps fixed,sweep,baseline,grid --objectives death,inc,ly --workers 6 --solver-workers 5
    python -m dp.run_pipeline --tag c6b --cuts 0.5 0.8 0.95 0.965 0.98 --steps headline,report --objectives death,inc --workers 6 --solver-workers 3
    python -m dp.sweep --kernels results/dp/kernels_c6b.npz --objective death --lams 0.001189 0.00101 0.00107 --tag c6bhi2 --cap 1500 --rounds 4 --rollouts 300 --workers 3
    python -m dp.surveillance_arms --run --n 1000000 --workers 6
    python -m dp.surveillance_arms --analyse --n 1000000
    python -m dp.surveillance_arms --analyse --n 1000000 --out eval_surveillance_us_n1000000.json
    python -m dp.run_quarterly --n 1000000 --workers 6
    python -m dp.paired_tables
    python -m dp.validate --kernels results/dp/kernels_c6b.npz --runs-none none_qr --runs-q10y q10y_qr --runs-q5y q5y_qr

A step whose output file already exists is skipped (`fixed`), so delete the stored file to recompute it.

**Common upper age rule (Table 3, S28).**

    python -m dp.age75_arms --solve --design a75 --lams 0.001 0.00108 --cap 600 --rounds 6 --rollouts 150 --workers 4
    python -m dp.age75_arms --solve --design s75 --lams 0.001 0.00101 --cap 600 --rounds 6 --rollouts 150 --workers 4
    python -m dp.age75_arms --run --arms us_q10y_surv,us_q10y_surv_to75 --policy a75:0.001:600 a75:0.00108:600 s75:0.001:600 s75:0.00101:600 --n 1000000 --workers 6
    python -m dp.age75_arms --analyse --n 1000000 --contrasts us_q10y_surv_to75::us_q10y_surv dp_a75c600_death_lam0.001::us_q10y_surv_to75 dp_a75c600_death_lam0.00108::us_q10y_surv_to75 dp_s75c600_death_lam0.001::us_q10y_surv dp_s75c600_death_lam0.00101::us_q10y_surv dp_a75c600_death_lam0.001::us_q10y_surv dp_a75c600_death_lam0.00108::us_q10y_surv dp_death_lam0.001189_surv::us_q10y_surv dp_s75c600_death_lam0.001::dp_a75c600_death_lam0.001 --mix dp_a75c600_death_lam0.00108::dp_a75c600_death_lam0.001::us_q10y_surv_to75 dp_s75c600_death_lam0.00101::dp_s75c600_death_lam0.001::us_q10y_surv

**Abstractions (Table 1B, S16; needs the cohorts).**

    python -m dp.ablate --force
    python -m dp.ablation_closed_loop --solve --workers 3
    python -m dp.ablation_closed_loop --run --n 1000000 --workers 6
    python -m dp.ablation_closed_loop --analyse --n 1000000

**Sensitivity and clinical analyses.**

    python -m dp.perturbed_engines --run --n 1000000 --workers 6
    python -m dp.perturbed_engines --analyse --n 1000000
    python -m dp.dx_age_decomposition --run --n 1000000 --workers 6
    python -m dp.dx_age_decomposition --analyse --n 1000000
    python -m dp.fixed_candidates --run --n 1000000 --workers 6
    python -m dp.fixed_candidates --analyse --n 1000000
    python -m dp.run_riskscore --n 1000000 --workers 6
    python -m dp.score_frontier --workers 5           # after run_riskscore: both write sweep_score*_death.json
    python -m dp.score_fixed --auc 0.60 --n 1000000 --workers 6
    python -m dp.report_riskscore --n 1000000
    python -m dp.robustness --solve --workers 3
    python -m dp.robustness --deploy --n 200000 --workers 6
    python -m dp.robustness --report --n 200000
    python -m dp.robustness_extension --run --workers 6
    python -m dp.robustness_extension --analyse
    python -m dp.tau_sensitivity --solve --workers 2  # needs the cohorts; see its docstring
    python -m dp.tau_sensitivity --deploy --n 200000 --workers 6
    python -m dp.tau_sensitivity --report --n 200000
    python -m dp.run_adherence --n 200000 --workers 6
    python -m dp.attendance_mnar --run --n 400000 --workers 6
    python -m dp.attendance_mnar --analyse --n 400000
    python -m dp.clinical_checks --run-policy --n 400000 --workers 6
    python -m dp.clinical_checks --run-rules --n-rules 250000 --workers 6
    python -m dp.clinical_checks --analyse --n 400000 --n-rules 250000
    python -m dp.clinical_checks --run-policy-compressed --n-check 100000 --workers 6
    python -m dp.clinical_checks --run-rules-compressed --ages 60 50 --n-rules 250000 --workers 6
    python -m dp.clinical_checks --analyse-compressed --n-rules 250000 --n-check 100000
    python -m dp.extra_tables --age75 --solve --cap 1500 --workers 2
    python -m dp.extra_tables --age75 --run --analyse --cap 1500 --n 1000000 --workers 6
    python -m dp.extra_tables --robustness --run --analyse --n 1000000 --workers 6
    python -m dp.extra_tables --by-sex --lifeyear --contrasts
    python -m dp.gap_table
    python -m dp.kernel_support
    python -m dp.risk_classes                         # needs the never-screened cohort

**Model-free learners.** The stored policies are evaluated on the evaluation persons by

    python -m dp.learner_comparison --run --workers 6
    python -m dp.learner_comparison --check           # same persons as the MOMDP arms?
    python cmost_rl/experiments/e1b_fqi_deaths_only.py --workers 6
    python cmost_rl/experiments/e1d_nfq_sensitivity.py --workers 6 --fit_procs 6 --threads 1      # needs PyTorch
    python -m dp.learner_comparison --analyse
    python -m dp.learner_comparison --replay

`e1b` re-creates the deaths-only tabular learner and its experience pool (deterministic); `e1c` and
`e1d` fit the neural learner on that pool. Neural fits differ from run to run, so a new fit gives
other policies than the stored ones, which are those the paper reports. The original tabular and
paired-rollout learners were trained with `cmost_rl/scripts/` (`sweep.py`, `train_smdp.py`).

Options named `--check-old-seeds`, and values called "first reported" in the code and result files,
refer to an earlier run of the analysis on the estimation persons. They are comparisons only and
enter no table or figure of the paper, except the learning curves of Figure 4B, which are the
evaluations made during training.

## Licence

GNU General Public License, version 3 or later (`LICENSE`). The engine is a Python port, with a
policy hook added, of CMOST (Colon Modeling with Open Source Tool) by Meher Prakash and Benjamin
Misselwitz, which is distributed under the same licence. If you use it, please also cite

> Prakash MK, Lang B, Heinrich H, Valli PV, Bauerfeind P, Sonnenberg A, et al. CMOST: an open-source
> framework for the microsimulation of colorectal cancer screening strategies. *BMC Med Inform Decis
> Mak* 2017;17:80. https://doi.org/10.1186/s12911-017-0458-9
