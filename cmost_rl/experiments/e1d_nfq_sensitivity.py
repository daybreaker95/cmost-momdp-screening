"""E1d: is the neural fitted-Q result an artefact of under-tuning?

The neural learner of E1c is refitted on the full 4.2 M-life pool with wider networks, longer
training, a lower learning rate, different support thresholds and other initialisation seeds. Each
greedy policy is evaluated on the evaluation persons of the MOMDP arms (--chunks 20 = all 1,000,000,
dp.engine_runner.BASE_SEED, population-paired with the MOMDP arms), and its efficiency is measured
by dp.learner_comparison --analyse as the extra colonoscopies per person needed to reach the MOMDP
frontier's mortality, with the frontier on the same persons. The first report evaluated the refits
on 200,000 persons; the first 4 chunks of every refit are simulated first.

Needs the experience pool of e1b_fqi_deaths_only.py (cmost_rl/results/experience) and torch. The
fits are not reproducible run to run, and the networks of the first report were not saved, so this
script refits every configuration; the greedy tables are now saved (results/policies_e1d) and can
be re-evaluated without refitting. Fits run in --fit_procs processes of --threads threads each
(fit_seconds is the wall-clock time of one fit under that load). Completed (configuration, price)
pairs are skipped on a re-run; when a pair is refitted, the engine chunks of its previous table
are deleted.

    python cmost_rl/experiments/e1d_nfq_sensitivity.py --workers 6 --fit_procs 6 --threads 1
    python -m dp.learner_comparison --analyse
"""
import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

RL_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
REPO = os.path.abspath(os.path.join(RL_ROOT, ".."))
POL_DIR = os.path.join(RL_ROOT, "results", "policies_e1d")
OUT_JSON = os.path.join(RL_ROOT, "results", "e1d_nfq_sensitivity.json")

CONFIGS = {
    "base (E1c)": {},
    "wide (256 units)": dict(hidden=256),
    "long (3000 steps)": dict(steps=3000),
    "wide + long, lr 1e-3": dict(hidden=256, steps=3000, lr=1e-3, batch=2048),
    "support n_min = 10": dict(n_min=10),
    "support n_min = 200": dict(n_min=200),
    "init seed 1": dict(seed=1),
    "init seed 2": dict(seed=2),
}
ONE_PRICE = {"init seed 1": [0.001561], "init seed 2": [0.001561]}
LAMS = [0.001189, 0.001561, 0.00205]


def tag_of(name, lam):
    return "rl_e1d_" + "".join(ch if ch.isalnum() else "_" for ch in name) + f"_lam{lam:g}"


def policy_path(name, lam):
    return os.path.join(POL_DIR, tag_of(name, lam)[3:] + ".npz")


def _setup():
    """Heavy imports (torch, the learners' package), done in the processes that need them only."""
    for pth in (REPO, os.path.dirname(os.path.abspath(__file__))):
        if pth not in sys.path:
            sys.path.insert(0, pth)
    from dp import learner_comparison as LC
    LC._use_learner_engine()
    import e1c_neural_offline as C
    return LC, C


_POOL = None


def _fit_one(task):
    """Worker: fit one (configuration, price) on the full pool, save its greedy table, return the row."""
    global _POOL
    name, lam, threads = task
    LC, C = _setup()
    from cmost_rl.agents.tabular_fqi import Experience, save_policy
    from cmost_rl.obs import ObsSpec
    from cmost_rl.transitions import RewardSpec
    C.torch.set_num_threads(threads)
    spec = ObsSpec()
    if _POOL is None:
        _POOL = (Experience(spec), Experience(spec))
        for _, _, pa, pb in C.batch_files():
            _POOL[0].merge(Experience.load(pa)); _POOL[1].merge(Experience.load(pb))
    pool_persons = _POOL[0].n_persons + _POOL[1].n_persons
    hp = dict(C.HP, **CONFIGS[name])
    rs = RewardSpec(lam=lam, w_death=1.0, w_inc=0.0, w_comp=0.0)
    t0 = time.time()
    qt = C.fit_backward(_POOL[0], _POOL[1], rs, **hp)
    t_fit = time.time() - t0
    path = policy_path(name, lam)
    save_policy(path, qt.greedy(), qt, rs, meta=dict(name="e1d_nfq_sensitivity", config=name, hp=hp, pool_persons=pool_persons))
    return dict(config=name, lam=lam, hp=hp, fit_seconds=t_fit, threads=threads, pool_persons=pool_persons,
                tag=tag_of(name, lam), policy=os.path.relpath(path, REPO).replace(os.sep, "/"), **C.describe(qt, spec))


def _save(rows, n_chunks):
    order = {(n, l): i for i, (n, l) in enumerate((n, l) for n in CONFIGS for l in ONE_PRICE.get(n, LAMS))}
    rows.sort(key=lambda r: order[(r["config"], r["lam"])])
    tmp = OUT_JSON + ".tmp"                             # written whole or not at all
    with open(tmp, "w") as f:
        json.dump(dict(n_chunks=n_chunks, rows=rows), f, indent=1, default=float)
    os.replace(tmp, OUT_JSON)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6, help="engine processes for the evaluation")
    ap.add_argument("--fit_procs", type=int, default=6, help="fits run at the same time")
    ap.add_argument("--threads", type=int, default=1, help="torch threads per fit")
    ap.add_argument("--chunks", type=int, default=20, help="evaluation chunks of 50,000 persons")
    ap.add_argument("--only", nargs="*", default=None, help="configuration names to run (default: all)")
    a = ap.parse_args()
    for pth in (REPO,):
        if pth not in sys.path:
            sys.path.insert(0, pth)
    from dp import learner_comparison as LC
    os.makedirs(POL_DIR, exist_ok=True)
    rows = []
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            rows = [r for r in json.load(f)["rows"] if os.path.exists(os.path.join(REPO, r["policy"]))]
    done = {(r["config"], r["lam"]) for r in rows}
    wanted = [(n, l) for n in CONFIGS if a.only is None or n in a.only for l in ONE_PRICE.get(n, LAMS)]
    tasks = [(n, l, a.threads) for n, l in wanted if (n, l) not in done]
    # longest fits first, so that they do not run alone at the end
    tasks.sort(key=lambda t: -(CONFIGS[t[0]].get("steps", 600) * CONFIGS[t[0]].get("hidden", 64)))
    print(f"[e1d] {len(done)} fits cached, {len(tasks)} to fit, {a.fit_procs} at a time, {a.threads} thread(s) each", flush=True)
    if tasks:
        for n, l, _ in tasks:                           # chunks of an earlier table of this pair are stale
            stale = os.path.dirname(LC.chunk_paths(tag_of(n, l), 1)[0])
            if os.path.isdir(stale):
                shutil.rmtree(stale)
            assert not os.path.exists(stale), f"chunks of an earlier fit are still there: {stale}"
        with ProcessPoolExecutor(max_workers=a.fit_procs) as ex:
            for f in as_completed([ex.submit(_fit_one, t) for t in tasks]):
                r = f.result()
                rows.append(r)
                _save(rows, a.chunks)
                print(f"[e1d] {r['config']:24s} lam {r['lam']:g}: fit {r['fit_seconds']:.0f}s, first colonoscopy m/f {r['first']}", flush=True)
    _save(rows, a.chunks)
    per_policy = [LC.learner_jobs(LC.learner_arm(policy_path(n, l)), tag_of(n, l), a.chunks) for n, l in wanted]
    first = min(4, a.chunks)                            # 200,000 persons of every refit before the rest
    jobs = [j for js in per_policy for j in js[:first]] + [j for js in per_policy for j in js[first:]]
    LC.run_learner_jobs(jobs, a.workers)
    for n, l in wanted:
        s = LC.summarise(LC.chunk_rows(LC.chunk_paths(tag_of(n, l), a.chunks)))
        print(f"[e1d] {n:24s} lam {l:g}: colos {s['colos']:.3f} deaths {s['deaths']:.1f} ({s['n']} evaluation persons)", flush=True)
    print("E1D DONE", OUT_JSON)


if __name__ == "__main__":
    main()
