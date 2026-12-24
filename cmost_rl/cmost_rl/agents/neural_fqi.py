"""Neural fitted-Q iteration on the same aggregated experience (optional
alternative to the tabular sweep; needs torch).

The regressor is a small MLP on embeddings of the discrete factors of the
observed cell.  Targets are computed from the previous iterate (target
network) exactly as in fitted-Q / DQN, but on the AGGREGATED keys
(cell, action, next): each key is one weighted sample with weight = count and
target = mean reward + V_prev(next).  Because the observed process is a DAG
over ages, K = number of decision ages (41) iterations propagate the values
fully; in practice the loss stabilises earlier.

Double-Q is implemented as in the tabular agent: two networks trained on the
two person halves; V used for half A's targets is Q_A(next, argmax Q_B(next)).
The greedy table is read out on all cells so that deployment uses the same
TablePolicyHook as the tabular agent.
"""
from __future__ import annotations

import numpy as np

from ..common import AGE_MIN, N_ACTIONS, WAIT, SCREEN
from ..obs import ObsSpec
from ..transitions import RewardSpec
from .tabular_fqi import Experience, QTable

try:
    import torch
    import torch.nn as nn
except Exception:   # pragma: no cover
    torch = None


class CellNet(nn.Module if torch is not None else object):
    def __init__(self, spec: ObsSpec, hidden=128, emb=8):
        super().__init__()
        self.spec = spec
        self.factors = spec.factors
        self.embs = nn.ModuleList([nn.Embedding(spec.sizes[f], emb) for f in self.factors])
        self.age_scale = 1.0 / (spec.sizes['age'] - 1)
        self.net = nn.Sequential(nn.Linear(emb * len(self.factors) + 2, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, N_ACTIONS))

    def forward(self, cells):
        parts = []
        for f, e in zip(self.factors, self.embs):
            v = (cells // self.spec.radix[f]) % self.spec.sizes[f]
            parts.append(e(v))
        age = ((cells // self.spec.radix['age']) % self.spec.sizes['age']).float() * self.age_scale
        tau = ((cells // self.spec.radix['tau']) % self.spec.sizes['tau']).float() / self.spec.sizes['tau']
        x = torch.cat(parts + [age[:, None], tau[:, None]], dim=1)
        return self.net(x)


def _fit_one(net, opt, cells, acts, targets, weights, epochs=3, batch=65536):
    n = len(cells)
    for _ in range(epochs):
        perm = torch.randperm(n, device=cells.device)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            q = net(cells[idx]).gather(1, acts[idx][:, None]).squeeze(1)
            loss = (weights[idx] * (q - targets[idx]) ** 2).sum() / weights[idx].sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return float(loss)


def fit_neural_double(exp_a: Experience, exp_b: Experience, rs: RewardSpec, iters=45, hidden=128, emb=8,
                      lr=1e-3, epochs=2, device=None, verbose=False, seed=0) -> QTable:
    assert torch is not None, 'torch is required for the neural agent'
    torch.manual_seed(seed)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    spec = exp_a.spec
    halves = []
    for exp in (exp_a, exp_b):
        cell, a, nxt = exp.unpack()
        r_mean = exp.reward_sum(rs, a) / exp.count
        h = dict(cell=torch.as_tensor(cell, device=device), a=torch.as_tensor(a, device=device),
                 nxt=torch.as_tensor(np.maximum(nxt, 0), device=device),
                 term=torch.as_tensor(nxt < 0, device=device),
                 r=torch.as_tensor(r_mean, dtype=torch.float32, device=device),
                 w=torch.as_tensor(exp.count, dtype=torch.float32, device=device))
        h['net'] = CellNet(spec, hidden, emb).to(device)
        h['opt'] = torch.optim.Adam(h['net'].parameters(), lr=lr)
        halves.append(h)
    all_cells = torch.arange(spec.n_cells, device=device)
    for it in range(iters):
        with torch.no_grad():
            QA = halves[0]['net'](all_cells); QB = halves[1]['net'](all_cells)
            VA = QA.gather(1, QB.argmax(1, keepdim=True)).squeeze(1)      # valued on A, chosen on B
            VB = QB.gather(1, QA.argmax(1, keepdim=True)).squeeze(1)
        losses = []
        for h, V in zip(halves, (VA, VB)):
            tgt = h['r'] + torch.where(h['term'], torch.zeros_like(h['r']), V[h['nxt']])
            losses.append(_fit_one(h['net'], h['opt'], h['cell'], h['a'], tgt, h['w'], epochs=epochs))
        if verbose and (it % 5 == 0 or it == iters - 1):
            print(f'  neural fqi it{it}: losses {losses[0]:.3e} {losses[1]:.3e}', flush=True)
    with torch.no_grad():
        QA = halves[0]['net'](all_cells).cpu().numpy(); QB = halves[1]['net'](all_cells).cpu().numpy()
    Q = 0.5 * (QA + QB)
    N = np.zeros((spec.n_cells, N_ACTIONS))
    for exp in (exp_a, exp_b):
        cell, a, _ = exp.unpack()
        np.add.at(N, (cell, a), exp.count)
    V = Q.max(axis=1)
    return QTable(spec, Q, N, V)
