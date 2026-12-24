"""E1c: a neural (function-approximation) model-free learner on the SAME experience as the tabular learner.

The tabular fitted-Q learner of E1b collected 4.2 M simulated lives (21 batches of 200,000, three
prices, one shared pool). Here the same batches, in the same order, are given to a neural fitted-Q
learner (Riedmiller 2005; the regression core of DQN, Mnih 2015) with the MOMDP's objective
(CRC deaths + lambda x colonoscopies), so the two learners differ only in the function approximator:

  * finite-horizon neural fitted-Q by backward induction over decision ages (the observed process
    is a DAG over ages): for age y = 80, ..., 40 a multilayer perceptron on embeddings of the
    observed state (sex, tau, last finding, number of colonoscopies, number positive, worst
    finding) regresses Q_y(x, a) on targets r + V_{y+1}(x') computed from the already-fitted
    networks of age y+1 (a frozen target, so values cannot drift through repeated bootstrapping);
  * double Q: two networks per age on the two person halves, each evaluating the other's greedy
    action;
  * support constraint (batch-constrained offline RL): the max in the target and the greedy policy
    range only over actions observed at least n_min times in that cell.

Learning curve: the learner is refitted on the pool after every batch and its greedy policy is
evaluated in the engine on 100,000 persons (the cmost_rl evaluation seeds, as for E1b); the final
policies (full 4.2 M pool) are evaluated on the evaluation persons of the MOMDP arms by
dp/learner_comparison.py.

Needs the experience of e1b_fqi_deaths_only.py (cmost_rl/results/experience). The fits are not
reproducible run to run (in the first report, refitting the base configuration with the same seed
gave other greedy policies than the saved ones), so a re-run gives other networks than
results/policies/aiim_e1c*_final_it0.npz; final tables are therefore written to --policies_dir
(default results/policies_regen).

    python cmost_rl/experiments/e1c_neural_offline.py --workers 6 [--test]      # needs torch
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

RL_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _rel(path):
    """Path relative to the repository root (as in results/first_reported and e1d_nfq_sensitivity.json),
    so that result files do not record where the repository is."""
    try:
        return os.path.relpath(path, os.path.dirname(RL_ROOT)).replace(os.sep, "/")
    except ValueError:                                  # another drive
        return os.path.basename(path)
sys.path.insert(0, RL_ROOT)
OUT = os.path.join(RL_ROOT, "results", "e1c")
os.makedirs(OUT, exist_ok=True)
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from cmost_rl import env  # noqa: E402
from cmost_rl.common import AGE_MIN, AGE_MAX, POLICIES  # noqa: E402
from cmost_rl.obs import ObsSpec, TAU_NEVER  # noqa: E402
from cmost_rl.transitions import RewardSpec  # noqa: E402
from cmost_rl.train import realised_cost, get_exit_values  # noqa: E402
from cmost_rl.agents.tabular_fqi import Experience, QTable, save_policy, spec_kwargs, first_screen_age  # noqa: E402

LAMS = [0.001189, 0.001561, 0.00205]
EXP_DIR = os.path.join(RL_ROOT, "results", "experience")
HP = dict(hidden=64, emb=6, lr=3e-3, steps=600, batch=512, n_min=50, scale=1000.0)


class AgeNet(nn.Module):
    """MLP over the non-age factors of the observed cell."""

    def __init__(self, spec, hidden, emb):
        super().__init__()
        self.spec = spec
        self.f = [f for f in spec.factors if f != "age"]
        self.embs = nn.ModuleList([nn.Embedding(spec.sizes[f], emb) for f in self.f])
        self.net = nn.Sequential(nn.Linear(emb * len(self.f) + 1, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 2))

    def forward(self, cells):
        parts = [e((cells // self.spec.radix[f]) % self.spec.sizes[f]) for f, e in zip(self.f, self.embs)]
        tau = ((cells // self.spec.radix["tau"]) % self.spec.sizes["tau"]).float()[:, None] / self.spec.sizes["tau"]
        return self.net(torch.cat(parts + [tau], 1))


def fit_backward(exp_a, exp_b, rs, hidden=64, emb=6, lr=3e-3, steps=600, batch=512, n_min=50, scale=1000.0, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    spec = exp_a.spec
    N = np.zeros((spec.n_cells, 2))
    H = []
    for exp in (exp_a, exp_b):
        cell, a, nxt = exp.unpack()
        np.add.at(N, (cell, a), exp.count)
        H.append(dict(cell=cell, a=a, nxt=nxt, age=spec.age_of(cell), r=exp.reward_sum(rs, a) / exp.count * scale,
                      w=exp.count.astype(np.float32)))
    supp = N >= n_min
    supp[~supp.any(1)] = True
    Q = [np.full((spec.n_cells, 2), -1e9, np.float32) for _ in range(2)]     # per half, masked
    V = [np.zeros(spec.n_cells, np.float32) for _ in range(2)]
    for y in range(AGE_MAX, AGE_MIN - 1, -1):
        blk = spec.cells_of_age(y)
        for h in range(2):
            d = H[h]
            m = d["age"] == y
            if not m.any():
                continue
            nx = d["nxt"][m]
            tgt = d["r"][m] + np.where(nx < 0, 0.0, V[h][np.maximum(nx, 0)])
            c = torch.as_tensor(d["cell"][m]); act = torch.as_tensor(d["a"][m])
            t = torch.as_tensor(tgt, dtype=torch.float32); w = torch.as_tensor(d["w"][m])
            net = AgeNet(spec, hidden, emb)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            p = (w / w.sum()).numpy().astype(np.float64)
            p = p / p.sum()
            for _ in range(steps):
                idx = torch.as_tensor(np.random.choice(len(p), size=min(batch, len(p) * 4), p=p))   # count-weighted
                q = net(c[idx]).gather(1, act[idx][:, None]).squeeze(1)
                loss = ((q - t[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            with torch.no_grad():
                Q[h][blk] = np.where(supp[blk], net(torch.as_tensor(blk)).numpy(), -1e9)
        # double-Q values for the next (earlier) age: chosen by the other half, valued by this half
        for h in range(2):
            choose = Q[1 - h][blk].argmax(1)
            V[h][blk] = Q[h][blk][np.arange(len(blk)), choose]
    Qm = 0.5 * (Q[0] + Q[1]) / scale
    Qm = np.where(supp, Qm, -1e9)
    return QTable(spec, Qm, N, Qm.max(1))


def batch_files(sfx=""):
    """E1b batches in collection order: (lambda index, iteration) -> (A, B) experience files."""
    out = []
    for lam in LAMS:
        for it in range(7):
            pa = glob.glob(os.path.join(EXP_DIR, f"train_aiim_e1b{sfx}_lam{lam:g}_deaths_it{it}__*_A.npz"))
            pb = [p.replace("_A.npz", "_B.npz") for p in pa]
            assert len(pa) == 1, (lam, it, pa)
            out.append((lam, it, pa[0], pb[0]))
    return out


def evaluate(table, spec, tag, rs, ev, n, workers):
    arm = dict(kind="table", spec=spec_kwargs(spec), table=table, eps=0.0, p_random=0.0)
    paths = env.run_arm(arm, tag, n, 25_000, workers=workers, verbose=False)
    eb = env.EpisodeBatch(paths)
    r = env.aggregate(eb)
    r["realised_cost"], _, r["realised_cost_se"] = realised_cost(eb, rs, ev, only_greedy=False, with_se=True)
    return r


def describe(qt, spec):
    c40 = [spec.encode(AGE_MIN, s, TAU_NEVER, 0, 0, 0, 0) for s in (1, 2)]
    tb = qt.greedy()
    return dict(pred_cost=[float(-qt.V[c]) for c in c40], first=[first_screen_age(tb, spec, s) for s in (1, 2)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--policies_dir", default=os.path.join(RL_ROOT, "results", "policies_regen"))
    ap.add_argument("--test", action="store_true", help="fit once on the full pool at lambda=0.001561 and stop")
    ap.add_argument("--seed_set", type=int, default=0, help="use the experience of E1b replicate k (0 = original)")
    ap.add_argument("--fit_seed", type=int, default=0)
    a = ap.parse_args()
    sfx = "" if a.seed_set == 0 else f"_s{a.seed_set}"
    HP["seed"] = a.fit_seed
    torch.set_num_threads(a.threads)
    spec, ev = ObsSpec(), get_exit_values()
    files = batch_files(sfx)
    pool = (Experience(spec), Experience(spec))
    if a.test:
        for _, _, pa, pb in files:
            pool[0].merge(Experience.load(pa)); pool[1].merge(Experience.load(pb))
        for lam in LAMS:
            t0 = time.time()
            qt = fit_backward(pool[0], pool[1], RewardSpec(lam=lam, w_death=1.0, w_inc=0.0, w_comp=0.0), **HP)
            print(lam, f"{time.time() - t0:.0f}s", describe(qt, spec), "screen cells", int(qt.greedy().sum()), flush=True)
        return
    path_json = os.path.join(OUT, f"e1c{sfx}_neural_learning_curves.json")
    curves = {f"aiim_e1c{sfx}_nfq_lam{l:g}_deaths": [] for l in LAMS}
    for k, (lam_b, it, pa, pb) in enumerate(files):
        pool[0].merge(Experience.load(pa)); pool[1].merge(Experience.load(pb))
        lam = lam_b                                   # the price the batch was collected for (as in E1b)
        rs = RewardSpec(lam=lam, w_death=1.0, w_inc=0.0, w_comp=0.0)
        t0 = time.time()
        qt = fit_backward(pool[0], pool[1], rs, **HP)
        r = evaluate(qt.greedy(), spec, f"eval_aiim_e1c{sfx}_nfq_lam{lam:g}_it{it}", rs, ev, 100_000, a.workers)
        rec = dict(it=it, pool_persons=pool[0].n_persons + pool[1].n_persons, **describe(qt, spec),
                   **{x: r[x] for x in ("colos_per_person", "crc_death_per_100k", "crc_death_se", "realised_cost")})
        rec["optimism_gap"] = rec["realised_cost"] - float(np.mean(rec["pred_cost"]))
        curves[f"aiim_e1c{sfx}_nfq_lam{lam:g}_deaths"].append(rec)
        print(f"[e1c] batch {k + 1}/21 lam {lam:g} it{it}: fit+eval {time.time() - t0:.0f}s; pool {rec['pool_persons']}; "
              f"colos {rec['colos_per_person']:.3f} deaths {rec['crc_death_per_100k']:.1f} ({rec['crc_death_se']:.1f}); "
              f"pred {np.mean(rec['pred_cost']):.5f} realised {rec['realised_cost']:.5f}; first {rec['first']}", flush=True)
        json.dump(dict(hp=HP, curves=curves), open(path_json, "w"), indent=1, default=float)
    finals = {}
    for lam in LAMS:
        rs = RewardSpec(lam=lam, w_death=1.0, w_inc=0.0, w_comp=0.0)
        qt = fit_backward(pool[0], pool[1], rs, **HP)
        os.makedirs(a.policies_dir, exist_ok=True)
        path = os.path.join(a.policies_dir, f"aiim_e1c{sfx}_nfq_lam{lam:g}_deaths_final_it0.npz")
        save_policy(path, qt.greedy(), qt, rs, meta=dict(name="e1c_neural_offline", hp=HP, pool_persons=pool[0].n_persons + pool[1].n_persons))
        finals[f"{lam:g}"] = dict(path=_rel(path), **describe(qt, spec))
        print("[e1c] final", lam, finals[f"{lam:g}"], flush=True)
    json.dump(dict(hp=HP, curves=curves, finals=finals), open(path_json, "w"), indent=1, default=float)
    print("FINAL_POLICIES", " ".join(v["path"] for v in finals.values()))


if __name__ == "__main__":
    main()
