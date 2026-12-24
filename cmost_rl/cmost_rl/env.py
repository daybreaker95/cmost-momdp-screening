"""Population environment: chunked, paired-seed, parallel runs of the real
CMOST engine under a policy hook.

One "episode batch" = one chunk of `n` persons simulated from birth to death
(100 years, quarterly) with the hook deciding SCREEN/WAIT once a year at ages
AGE_MIN..AGE_MAX.  Everything the learner needs is written to one .npz:

    per person : sex, risk (latent individual_risk, for analysis only),
                 dx_year / dx_stage (0 if never diagnosed), death_year (int,
                 101 = alive at 100), death_time (float), death_cause
                 (1 other / 2 CRC / 3 complication / 0 alive), n_policy_colo
    per decision year (100 x n, int8):
                 act   -- 0/1 action taken (-1: no decision)
                 dstate-- engine 18-state at decision time (-1: no decision)
    colonoscopy log : (z, y, outcome) with outcome = finding 0..3 or -1 = exit
                 (cancer detected at the colonoscopy or complication death)

Arms run on identical chunk seeds (population + RNG stream) so that outcome
differences between arms are paired.  Results are cached per (arm tag, seed)
so nothing is ever simulated twice.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .common import ROOT, ENGINE_DIR, RUNS, AGE_MIN, AGE_MAX, DC_CRC, DC_COMP

BASE_SEED_EVAL = 20260914          # evaluation seeds (paired across all arms)
BASE_SEED_TRAIN = 30260914         # training seeds (fresh per iteration)


def chunk_seeds(n_chunks: int, base: int = BASE_SEED_EVAL, offset: int = 0):
    return [base + offset + 1000 * i for i in range(n_chunks)]


def _risk_class(individual_risk, cuts):
    if not cuts:
        return None
    from .engine.params import individual_risk_pool
    pool = individual_risk_pool()
    thr = np.array([np.quantile(pool, c) for c in cuts], float)
    return np.searchsorted(thr, np.asarray(individual_risk, float), side='right').astype(np.int8)


def run_chunk(job: dict) -> str:
    """Worker: simulate one chunk under job['arm'], write job['out_path']."""
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    for pth in (ROOT, ENGINE_DIR):
        if pth not in sys.path:
            sys.path.insert(0, pth)
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    from cmost_rl.engine.params import prepare_simulation_params, engine_args
    from cmost_rl.hooks import build_hook
    from NumberCrunching_policy import NumberCrunching_policy

    arm, seed, n = job['arm'], int(job['seed']), int(job['n'])
    out_path = job['out_path']
    if os.path.exists(out_path) and not job.get('force', False):
        return out_path
    t0 = time.time()
    n_clone = int(job.get('n_clone', 0))
    crn = bool(job.get('crn', False))
    n_total = n + n_clone
    np.random.seed(seed)
    p = prepare_simulation_params(n_total)      # the first n draws are identical to a plain n-person run
    if arm.get('risk_alpha') is not None:            # scenario: individual_risk -> r^alpha / E_pool[r^alpha]
        from cmost_rl.engine.params import individual_risk_pool
        a = float(arm['risk_alpha'])
        p['individual_risk'] = np.asarray(p['individual_risk'], float) ** a / float(np.mean(individual_risk_pool() ** a))
    # sensitivity scenarios on the natural history / test (Zaika et al.-style one-way variations)
    if arm.get('colo_det_mult') is not None:          # adenoma detection by colonoscopy (stages 1-6)
        cd = np.array(p['stage_variables']['Colo_Detection'], float)
        cd[:6] = np.minimum(cd[:6] * float(arm['colo_det_mult']), 1.0)
        p['stage_variables']['Colo_Detection'] = cd
    if arm.get('new_polyp_mult') is not None:         # adenoma onset rate
        p['new_polyp'] = np.asarray(p['new_polyp'], float) * float(arm['new_polyp_mult'])
    if arm.get('prog_mult') is not None:              # adenoma progression rate (inverse dwell time)
        p['age_progression'] = np.minimum(np.asarray(p['age_progression'], float) * float(arm['prog_mult']), 1.0)
    surveil = bool(arm.get('surveillance', False))   # CMOST's built-in post-polypectomy surveillance (comparator arms only)
    p['flag']['Polyp_Surveillance'] = surveil
    if arm.get('surv_age_max'):
        p['flag']['Surveillance_age_max'] = int(arm['surv_age_max'])
    p['flag']['Cancer_Surveillance'] = False
    if arm.get('engine_flags'):                       # extra engine flags (e.g. Polyp_Surveillance_post_dx_only)
        p['flag'].update(arm['engine_flags'])
    sex = np.asarray(p['gender_arr']).astype(np.int8)
    risk = np.asarray(p['individual_risk'], float)
    rc = _risk_class(risk, arm.get('risk_cuts')) if arm.get('kind') in ('table', 'table_stoch') else None
    hook = build_hook(arm, n, sex, seed, risk_class=rc)

    act = np.full((100, n_total), -1, dtype=np.int8)
    dstate = np.full((100, n_total), -1, dtype=np.int8)
    ncr = np.zeros(n_total, dtype=np.int32)
    srec = np.zeros((100, n_total), dtype=np.int8) if surveil else None
    ident = np.arange(n_total, dtype=np.int64)
    with contextlib.redirect_stdout(io.StringIO()):
        out = NumberCrunching_policy(*engine_args(p), policy_hook=hook, action_recorder=act,
                                     decision_state_recorder=dstate, n_colo_recorder=ncr,
                                     policy_hook_age_min=AGE_MIN, policy_hook_age_max=AGE_MAX,
                                     crn_seed=(seed if crn else None), crn_from_year=AGE_MIN,
                                     n_active=(n if n_clone > 0 else None), ident=ident,
                                     **({'surv_recorder': srec} if surveil else {}))
    # clones inherit sex / risk from their original inside the engine (in-place copies)
    sex = np.asarray(p['gender_arr']).astype(np.int8)
    risk = np.asarray(p['individual_risk'], float)
    DeathCause = np.asarray(out[2]).astype(np.int8)
    DeathTime = np.asarray(out[4], float)                      # y + (q-1)/4 ; 0 = alive at end
    DiagnosedCancer = np.asarray(out[25])                       # (100, n) stage 7..10 at dx year
    death_year = np.where(DeathTime == 0, 101, np.floor(DeathTime)).astype(np.int16)
    dx_any = DiagnosedCancer > 0
    diagnosed = dx_any.any(axis=0)
    dx_year = np.where(diagnosed, dx_any.argmax(axis=0) + 1, 0).astype(np.int16)
    dx_stage = np.where(diagnosed, DiagnosedCancer[np.maximum(dx_year - 1, 0), np.arange(n_total)], 0).astype(np.int8)
    n_policy_colo = (act == 1).sum(axis=0).astype(np.int16)

    crc_death40 = (DeathCause == DC_CRC) & (DeathTime >= 40)
    comp_death40 = (DeathCause == DC_COMP) & (DeathTime >= 40)
    orig = slice(0, n)
    summary = dict(n=n, seed=seed, arm={k: v for k, v in arm.items() if k != 'table'}, n_clone=n_clone, crn=crn,
                   crc_death=int(crc_death40[orig].sum()), comp_death=int(comp_death40[orig].sum()),
                   diagnosed=int(diagnosed[orig].sum()), diagnosed_40=int((dx_year[orig] >= 40).sum()),
                   policy_colos=int(n_policy_colo[orig].sum()), total_colos=int(ncr[orig].sum()),
                   life_years_from40=float(np.maximum(death_year[orig] - 1 - 40, 0).sum()),
                   elapsed_sec=time.time() - t0)
    if surveil:
        summary['surv_colos'] = int(srec[:, orig].sum())
        summary['surv_colos_40_80'] = int(srec[AGE_MIN - 1:AGE_MAX, orig].sum())
    if hook is not None and hasattr(hook, 'counters'):
        summary['hook_counters'] = hook.counters()
    save = dict(summary=json.dumps(summary), sex=sex, risk=risk.astype(np.float32),
                dx_year=dx_year, dx_stage=dx_stage, death_year=death_year,
                death_time=DeathTime.astype(np.float32), death_cause=DeathCause,
                n_policy_colo=n_policy_colo, n_total_colo=ncr.astype(np.int16),
                act=act[AGE_MIN - 1:AGE_MAX], dstate=dstate[AGE_MIN - 1:AGE_MAX])
    try:                                              # CMOST cost module, per calendar year of age (USD)
        money = out[22]
        for k in ('Treatment', 'Screening', 'FollowUp', 'Other'):
            save['money_' + k] = np.asarray(money[k], float)
    except Exception:
        pass
    if surveil:
        save['n_surv_colo'] = srec.sum(axis=0).astype(np.int16)
        save['n_surv_colo_40_80'] = srec[AGE_MIN - 1:AGE_MAX].sum(axis=0).astype(np.int16)
    if n_clone > 0:
        save['ident'] = ident
        save['is_orig'] = np.arange(n_total) < n
    if rc is not None:
        save['risk_class'] = rc
    if hook is not None:
        for k, v in hook.log_arrays().items():
            save[k] = v
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + f'.tmp{os.getpid()}.npz'
    np.savez_compressed(tmp, **save)
    os.replace(tmp, out_path)
    return out_path


def arm_dir(tag: str) -> str:
    return os.path.join(RUNS, tag)


def job_list(arm: dict, tag: str, n_total: int, chunk: int, seeds=None, base=BASE_SEED_EVAL, offset=0, **kw):
    n_chunks = int(np.ceil(n_total / chunk))
    seeds = seeds if seeds is not None else chunk_seeds(n_chunks, base, offset)
    jobs = []
    for s in seeds[:n_chunks]:
        out_path = os.path.join(arm_dir(tag), f'seed{s}_n{chunk}.npz')
        jobs.append(dict(arm=arm, seed=int(s), n=int(chunk), out_path=out_path, **kw))
    return jobs


def run_jobs(jobs, workers=8, verbose=True):
    todo = [j for j in jobs if not os.path.exists(j['out_path']) or j.get('force', False)]
    if verbose:
        print(f'[env] {len(jobs) - len(todo)} cached, {len(todo)} to run, workers={workers}', flush=True)
    if todo:
        t0 = time.time()
        if workers <= 1:
            for i, j in enumerate(todo):
                run_chunk(j)
                if verbose:
                    print(f'  [{i + 1}/{len(todo)}] {os.path.relpath(j["out_path"], RUNS)} ({time.time() - t0:.0f}s)', flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(run_chunk, j): j for j in todo}
                for i, f in enumerate(as_completed(futs)):
                    f.result()
                    if verbose:
                        print(f'  [{i + 1}/{len(todo)}] {os.path.relpath(futs[f]["out_path"], RUNS)} ({time.time() - t0:.0f}s)', flush=True)
    return [j['out_path'] for j in jobs]


def run_arm(arm: dict, tag: str, n_total: int, chunk: int = 25_000, workers: int = 8, seeds=None,
            base=BASE_SEED_EVAL, offset=0, verbose=True, **kw):
    """Simulate `n_total` persons under `arm`, cached under results/runs/<tag>/."""
    return run_jobs(job_list(arm, tag, n_total, chunk, seeds=seeds, base=base, offset=offset, **kw),
                    workers=workers, verbose=verbose)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
class EpisodeBatch:
    """All chunks of one arm concatenated (persons re-indexed 0..N-1)."""

    def __init__(self, paths):
        self.paths = list(paths)
        parts = [self._load(p) for p in self.paths]
        self.summaries = [q.pop('summary') for q in parts]
        off = 0
        self.chunk_offsets = []
        for q in parts:
            q['log_z'] = q['log_z'] + off
            if 'clone_of' in q:                       # per-chunk person indices -> global
                q['clone_of'] = np.where(q['clone_of'] >= 0, q['clone_of'] + off, -1)
            self.chunk_offsets.append(off)
            off += len(q['sex'])
        keys = parts[0].keys()
        self.d = {}
        for k in keys:
            arrs = [q[k] for q in parts]
            self.d[k] = np.concatenate(arrs, axis=1 if arrs[0].ndim == 2 else 0)
        self.n = len(self.d['sex'])
        self.chunk_id = np.repeat(np.arange(len(parts)), [len(q['sex']) for q in parts])

    @staticmethod
    def _load(path):
        z = np.load(path, allow_pickle=True)
        d = {k: z[k] for k in z.files if k != 'summary'}
        d['summary'] = json.loads(str(z['summary']))
        for k in ('log_z', 'log_y', 'log_o'):
            if k not in d:
                d[k] = np.zeros(0, dtype=np.int32 if k == 'log_z' else (np.int16 if k == 'log_y' else np.int8))
        return d

    def __getitem__(self, k):
        return self.d[k]

    def __contains__(self, k):
        return k in self.d


def load_arm(tag: str, n_total: int = None, chunk: int = 25_000, seeds=None, base=BASE_SEED_EVAL, offset=0) -> EpisodeBatch:
    if seeds is None:
        n_chunks = int(np.ceil(n_total / chunk))
        seeds = chunk_seeds(n_chunks, base, offset)
    paths = [os.path.join(arm_dir(tag), f'seed{s}_n{chunk}.npz') for s in seeds]
    return EpisodeBatch(paths)


# ---------------------------------------------------------------------------
# Outcome aggregation (evaluation metrics, chunk-level SEs, paired contrasts)
# ---------------------------------------------------------------------------
def chunk_rows(batch: EpisodeBatch):
    """Per-chunk outcome counts (the unit of the chunk-level SE); clone slots
    of branching runs are excluded (originals only)."""
    rows = []
    dc = batch['death_cause']; dt = batch['death_time']; dxy = batch['dx_year']
    orig = batch['is_orig'] if 'is_orig' in batch else np.ones(batch.n, bool)
    for c in range(len(batch.summaries)):
        m = (batch.chunk_id == c) & orig
        rows.append(dict(
            n=int(m.sum()),
            crc_death=int(((dc == DC_CRC) & (dt >= 40) & m).sum()),
            comp_death=int(((dc == DC_COMP) & (dt >= 40) & m).sum()),
            diagnosed=int(((dxy > 0) & m).sum()),
            diagnosed_40=int(((dxy >= 40) & m).sum()),
            policy_colos=int(batch['n_policy_colo'][m].sum()),
            total_colos=int(batch['n_total_colo'][m].sum()),
            life_years=float(np.maximum(batch['death_year'][m].astype(int) - 1 - 40, 0).sum()),
            surv_colos=int(batch['n_surv_colo'][m].sum()) if 'n_surv_colo' in batch else 0,
            surv_colos_40_80=int(batch['n_surv_colo_40_80'][m].sum()) if 'n_surv_colo_40_80' in batch else 0,
        ))
    return rows


def aggregate(batch: EpisodeBatch) -> dict:
    per = chunk_rows(batch)
    n = sum(r['n'] for r in per)
    tot = lambda k: sum(r[k] for r in per)
    per100k = lambda k: tot(k) / n * 1e5
    out = dict(n=n, n_chunks=len(per),
               crc_death_per_100k=per100k('crc_death'), comp_death_per_100k=per100k('comp_death'),
               incidence_per_100k=per100k('diagnosed'), incidence40_per_100k=per100k('diagnosed_40'),
               colos_per_person=tot('policy_colos') / n, total_colos_per_person=tot('total_colos') / n,
               life_years_from40=tot('life_years') / n)
    out['surv_colos_per_person'] = tot('surv_colos') / n
    out['surv_colos_40_80_per_person'] = tot('surv_colos_40_80') / n

    def se(k, scale):
        v = np.array([r[k] / r['n'] * scale for r in per])
        return float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float('nan')
    out['crc_death_se'] = se('crc_death', 1e5)
    out['incidence_se'] = se('diagnosed', 1e5)
    out['colos_se'] = se('policy_colos', 1.0)
    return out


def efficiency(arm: dict, base: dict) -> dict:
    """Reductions vs the no-screening arm and per-1000-colonoscopy efficiency."""
    dd = base['crc_death_per_100k'] - arm['crc_death_per_100k']
    di = base['incidence_per_100k'] - arm['incidence_per_100k']
    c = arm['colos_per_person']
    return dict(deaths_averted_per_100k=dd, cases_averted_per_100k=di,
                death_reduction_pct=100 * dd / base['crc_death_per_100k'],
                incidence_reduction_pct=100 * di / base['incidence_per_100k'],
                deaths_averted_per_1000_colos=(dd / 1e5 * 1e3 / c) if c > 0 else float('nan'),
                cases_averted_per_1000_colos=(di / 1e5 * 1e3 / c) if c > 0 else float('nan'))


def paired_diff(batch_a: EpisodeBatch, batch_b: EpisodeBatch, key='crc_death'):
    """Chunk-paired difference (A - B) per 100k (or per person for colos)."""
    ra, rb = chunk_rows(batch_a), chunk_rows(batch_b)
    assert [s['seed'] for s in batch_a.summaries] == [s['seed'] for s in batch_b.summaries], 'arms not paired'
    scale = 1.0 if key in ('policy_colos', 'total_colos', 'life_years') else 1e5
    d = np.array([(a[key] - b[key]) / a['n'] * scale for a, b in zip(ra, rb)])
    return float(d.mean()), (float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float('nan'))
