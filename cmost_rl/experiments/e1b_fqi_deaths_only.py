"""E1b (reduced): the tabular fitted-Q learner retrained with the MOMDP's objective and budget.

Objective: CRC deaths + lambda x colonoscopies (w_inc = 0, w_comp = 0, exactly the MOMDP mortality
objective) at the MOMDP's prices lambda = 0.001189, 0.001561, 0.00205. Budget: one experience pool
shared across the three prices, 3 x 7 iterations x 200,000 lives = 4.2 M simulated lives (the MOMDP
used 4.0 M), after which every price is refitted on the full pool. Per-iteration engine evaluations
(100,000 persons, cmost_rl evaluation seeds) give the learning curve; the final policies are then
evaluated on the evaluation persons of the MOMDP arms by dp/learner_comparison.py.

The run is deterministic given --seed_set: it re-creates the experience of the reported run
(cmost_rl/results/experience, needed by e1c_neural_offline.py and e1d_nfq_sensitivity.py) and the
reported tables. Tables are written to --policies_dir (default results/policies_regen), so that the
policies evaluated in the manuscript (results/policies) are not overwritten; compare the two with
--compare.

    python cmost_rl/experiments/e1b_fqi_deaths_only.py --workers 6
    python cmost_rl/experiments/e1b_fqi_deaths_only.py --compare
"""
import argparse
import json
import os
import sys

RL_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _rel(path):
    """Path relative to the repository root (as in results/first_reported and e1d_nfq_sensitivity.json),
    so that result files do not record where the repository is."""
    try:
        return os.path.relpath(path, os.path.dirname(RL_ROOT)).replace(os.sep, "/")
    except ValueError:                                  # another drive
        return os.path.basename(path)
sys.path.insert(0, RL_ROOT)
OUT = os.path.join(RL_ROOT, "results", "e1b")
os.makedirs(OUT, exist_ok=True)
import numpy as np  # noqa: E402
import cmost_rl.train as TRAIN  # noqa: E402
from cmost_rl.common import POLICIES  # noqa: E402
from cmost_rl.train import Trainer, get_exit_values  # noqa: E402
from cmost_rl.transitions import RewardSpec  # noqa: E402
from cmost_rl.obs import ObsSpec  # noqa: E402
from cmost_rl.agents.tabular_fqi import FQIConfig, Experience  # noqa: E402

LAMS = [0.001189, 0.001561, 0.00205]
DONE = os.path.join(OUT, "done")
os.makedirs(DONE, exist_ok=True)


class MarkedTrainer(Trainer):
    def collect(self, it, tag=None):
        r = super().collect(it, tag)
        open(os.path.join(DONE, f"iter_{self.name}_{it}.done"), "w").close()
        return r


def compare(policies_dir, sfx):
    """Regenerated final tables against the policies evaluated in the manuscript."""
    ok = True
    for lam in LAMS:
        name = f"aiim_e1b{sfx}_lam{lam:g}_deaths_final_it0.npz"
        a, b = os.path.join(policies_dir, name), os.path.join(POLICIES, name)
        if not (os.path.exists(a) and os.path.exists(b)):
            print(f"{name}: missing ({'regenerated' if not os.path.exists(a) else 'reference'})"); ok = False; continue
        ta, tb = np.load(a)["table"], np.load(b)["table"]
        same = bool(np.array_equal(ta, tb))
        ok = ok and same
        print(f"{name}: {'identical' if same else f'{int((ta != tb).sum())} of {ta.size} cells differ'} "
              f"({int(tb.sum())} SCREEN cells in the reference)")
    print("regenerated tables", "reproduce" if ok else "DO NOT reproduce", "the evaluated policies")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--iters", type=int, default=7)
    ap.add_argument("--n_train", type=int, default=200_000)
    ap.add_argument("--seed_set", type=int, default=0, help="0 = original run; k > 0 = independent replicate k")
    ap.add_argument("--policies_dir", default=os.path.join(RL_ROOT, "results", "policies_regen"))
    ap.add_argument("--compare", action="store_true", help="only compare regenerated and evaluated final tables")
    a = ap.parse_args()
    sfx = "" if a.seed_set == 0 else f"_s{a.seed_set}"
    if a.compare:
        compare(a.policies_dir, sfx)
        return
    os.makedirs(a.policies_dir, exist_ok=True)
    TRAIN.POLICIES = a.policies_dir                    # Trainer.save writes here
    base = 50_000_000 if a.seed_set == 0 else 100_000_000 + 10_000_000 * a.seed_set
    ev, spec = get_exit_values(), ObsSpec()
    pool = (Experience(spec), Experience(spec))
    curves, finals = {}, {}
    for i, lam in enumerate(LAMS):
        name = f"aiim_e1b{sfx}_lam{lam:g}_deaths"
        rs = RewardSpec(lam=lam, w_death=1.0, w_inc=0.0, w_comp=0.0)
        tr = MarkedTrainer(name, rs, spec=spec, cfg=FQIConfig(kappa=30.0, kappa_coarse=30.0, age_bw=0),
                           n_train=a.n_train, n_eval=100_000, chunk=25_000, workers=a.workers, pool=pool, ev=ev,
                           seed_offset=base + 1_000_000 * i)
        hist = tr.run(n_iter=a.iters, auto_stop=False)
        pool = tr.pool
        curves[name] = [dict(it=h["it"], pool_persons=h["pool_persons"], **{k: h["eval"][k] for k in
                        ("colos_per_person", "crc_death_per_100k", "crc_death_se", "realised_cost", "optimism_gap")})
                        for h in hist if "eval" in h]
        json.dump(curves, open(os.path.join(OUT, f"e1b{sfx}_learning_curves.json"), "w"), indent=1, default=float)
    # refit every price on the complete pool (4.2 M lives) and save the final tables
    for lam in LAMS:
        name = f"aiim_e1b{sfx}_lam{lam:g}_deaths_final"
        tr = Trainer(name, RewardSpec(lam=lam, w_death=1.0, w_inc=0.0, w_comp=0.0), spec=spec,
                     cfg=FQIConfig(kappa=30.0, kappa_coarse=30.0, age_bw=0), pool=pool, ev=ev, workers=a.workers)
        tr.fit()
        finals[lam] = dict(path=_rel(tr.save(0)), pool_persons=tr.pool_persons)
    json.dump(dict(curves=curves, finals=finals), open(os.path.join(OUT, f"e1b{sfx}_learning_curves.json"), "w"),
              indent=1, default=float)
    print(" ".join(v["path"] for v in finals.values()))
    compare(a.policies_dir, sfx)


if __name__ == "__main__":
    main()
