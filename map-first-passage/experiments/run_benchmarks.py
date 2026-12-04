"""Run actual reproducible benchmarks (no synthetic timings).

Example:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python experiments/run_benchmarks.py --suite paper --repeats 5
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path
import numpy as np
import scipy
import scipy.linalg as la
from threadpoolctl import threadpool_info, threadpool_limits

from map_solvers import (make_model, MAPModel, fixed_point, fluid_embedding,
                         newton_krylov, infnorm)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output'/'results'
OUT.mkdir(parents=True, exist_ok=True)


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value))


def experiment(model, methods, repeats=5, reference=True):
    runners = {
        'algorithm2_syl': lambda: fixed_point(model, method='syl'),
        'algorithm2_cached_schur': lambda: fixed_point(model, method='schur'),
        'algorithm2_shared_phi': lambda: fixed_point(model),
        'fluid_embedding': lambda: fluid_embedding(model),
        'newton_preconditioned': lambda: newton_krylov(model),
        'newton_unpreconditioned': lambda: newton_krylov(model, precondition=False),
    }
    outcomes = {}
    times = {key: [] for key in methods}
    rng = np.random.default_rng(20261204+model.s)
    for r in range(repeats):
        for key in rng.permutation(methods):
            U, X, info = runners[key]()
            times[key].append(info['seconds'])
            outcomes[key] = (U, X, info)
    if reference and model.kind != 'point':
        if 'fluid_embedding' in outcomes:
            Ur, Xr, _ = outcomes['fluid_embedding']
        else:
            Ur, Xr, _ = fluid_embedding(model)
    else:
        Ur, Xr, _ = outcomes['algorithm2_shared_phi']
    rows = []
    curves = {}
    matrices = {}
    for key in methods:
        U, X, info = outcomes[key]
        res_method = 'shared' if model.kind == 'point' else 'syl'
        residual = infnorm(model.residual(U, X, method=res_method))
        err = max(infnorm(U-Ur), infnorm(X-Xr))
        V, Vr = np.vstack((np.eye(model.m), U)), np.vstack((np.eye(model.m), Ur))
        prob_error = infnorm(V@la.expm(X)-Vr@la.expm(Xr))
        structure = model.structure(U, X)
        row = dict(model=model.name, s=model.s, m=model.m, l=model.l,
                   q=model.q, lambda_diag=float(np.diag(model.B).max()),
                   method=key, repeats=repeats, seconds_median=float(np.median(times[key])),
                   seconds_min=min(times[key]), seconds_max=max(times[key]),
                   residual_independent=residual, reference_error=err,
                   probability_at_level1_error=prob_error,
                   converged=info.get('converged', True),
                   outer_steps=info.get('outer_steps', 0),
                   newton_steps=info.get('newton_steps', 0),
                   adda_steps=info.get('steps', info.get('inner_steps', None)),
                   warm_steps=info.get('warm_steps', 0),
                   warm_adda_steps=info.get('warm_adda_steps', None),
                   matvecs=info.get('matvecs', 0), fallback=info.get('fallback', 0),
                   **structure)
        rows.append(row)
        curves[key] = info.get('history', [])
        matrices[key+'_U'] = U
        matrices[key+'_X'] = X
        print(json.dumps(row), flush=True)
    return rows, curves, times, matrices


def save_suite(name, rows, details, matrices):
    stamp = dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                 platform=platform.platform(), cpu_count=os.cpu_count(),
                 threadpools=threadpool_info(), seed=20261204,
                 timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                 stopping='Algorithm2 and Newton: physical original-equation infinity residual <= 1e-12. Fluid and all inner ADDA: step tolerance 4e-15*(1+norm), followed by an independent physical-residual check.',
                 note='Reimplemented paper algorithms, not author code; single BLAS thread; independent residual evaluation excluded from timings. reference_error is solution disagreement, not rigorous forward error. Newton time includes two ADDA warm starts; adda_steps is unrecorded (null) for Newton.')
    with (OUT/f'{name}.json').open('w') as f:
        json.dump(dict(environment=stamp, rows=rows, details=details), f, indent=2, default=serial)
    if rows:
        with (OUT/f'{name}.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(OUT/f'{name}_solutions.npz', **matrices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['paper', 'nearcritical', 'nonph', 'random', 'ablation'], default='paper')
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    models = []
    if args.suite == 'paper':
        for s in [15, 30, 45, 60, 75]:
            models.append(make_model(3, s))
        methods = ['algorithm2_syl', 'algorithm2_cached_schur',
                   'algorithm2_shared_phi', 'fluid_embedding', 'newton_preconditioned']
    elif args.suite == 'ablation':
        models = [make_model(1, s) for s in [15, 30, 60]]
        models += [make_model(2, s) for s in [15, 30, 60]]
        methods = ['algorithm2_shared_phi', 'fluid_embedding', 'newton_preconditioned',
                   'newton_unpreconditioned']
    elif args.suite == 'nearcritical':
        for q in [.01, .001, .0001, .000001]:
            mo = make_model(3, 15, q=q, lam=1/3, conservative=True)
            mo.name += f'_q{q:g}'
            models.append(mo)
        methods = ['algorithm2_shared_phi', 'fluid_embedding', 'newton_preconditioned']
    elif args.suite == 'nonph':
        for s in [9, 15, 30]:
            mo = make_model(3, s, q=.01, lam=.3, conservative=True, kind='point')
            models.append(mo)
        methods = ['algorithm2_shared_phi', 'newton_preconditioned']
    elif args.suite == 'random':
        for seed in range(5):
            rng = np.random.default_rng(61204+seed)
            s, sb, su = 9, 3, 3
            rates = rng.uniform(.03, .4, (s, s)); np.fill_diagonal(rates, 0.)
            Q = rates-np.diag(rates.sum(1))
            jump = .4*rates
            Qbar = Q-jump
            B = jump+np.diag(rng.uniform(.05, .3, s))
            mu = np.r_[rng.uniform(-1, 2, sb), rng.uniform(.2, 2, su), -rng.uniform(.2, 3, s-sb-su)]
            sig2 = np.r_[rng.uniform(.2, 2, sb), np.zeros(s-sb)]
            models.append(MAPModel(Q, Qbar, B, mu, sig2, sb, su, .03, 'star', 3, f'random_seed{seed}'))
        methods = ['algorithm2_shared_phi', 'fluid_embedding', 'newton_preconditioned']
    allrows, details, mats = [], {}, {}
    # Do a small untimed warmup before repeated measurements.
    warmup = make_model(3, 6, l=3)
    fixed_point(warmup); newton_krylov(warmup); fluid_embedding(warmup)
    for idx, mo in enumerate(models):
        rows, curves, times, matrices = experiment(mo, methods, args.repeats)
        allrows += rows
        details[mo.name] = dict(curves=curves, timings=times,
                               Q_rowsums=mo.Q.sum(1), mu=mo.mu)
        mats.update({f'case{idx}_{k}':v for k,v in matrices.items()})
        # Checkpoint after each entire case.
        save_suite(args.suite, allrows, details, mats)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
