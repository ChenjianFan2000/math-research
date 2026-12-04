"""Critical MAP continuation experiments, including failed starts.

Run with OPENBLAS_NUM_THREADS=1 python3 experiments/critical_continuation.py.
Only this driver is edited by the mathematical-audit subagent. It uses the
shared solver's initial=(U, X) interface and records every attempt. Timings
are observational wall times, not repeated benchmark medians.

For q=0 and kappa=0 the full Jacobian is singular. Solving first at positive
killing q and projecting onto the exact conservation manifold supplies a
closer initial point for the reduced, nonsingular problem. This is a local
continuation safeguard, not a global convergence theorem.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
import scipy
import scipy.linalg as la

from map_solvers import make_model, newton_krylov, fluid_embedding, infnorm


def project_conservation(U, X):
    U, X = U.copy(), X.copy()
    X -= np.diag(X.sum(1))
    mass = U.sum(1)
    if np.any(mass <= 0):
        raise ValueError('Continuation seed has a nonpositive row mass')
    U /= mass[:, None]
    return U, X


def verify(model, U, X):
    return dict(
        shared_residual=infnorm(model.residual(U, X)),
        independent_sylvester_residual=infnorm(model.residual(U, X, method='syl')),
        x_rowsum_error=float(np.max(np.abs(X.sum(1)))),
        u_rowsum_error=float(np.max(np.abs(U.sum(1)-1))),
        structure=model.structure(U, X),
    )


def short(info):
    return {k: v for k, v in info.items() if k != 'history'}


def run(sizes, output):
    report = dict(
        experiment='Conservation-constrained Newton at kappa=0, with positive-q initialization',
        numpy_version=np.__version__, scipy_version=scipy.__version__,
        thread_environment={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS')},
        model=dict(lam=1/3, q_target=0., conservative_endpoints=True,
                   common_jump='paper Example 3 normalized ten-phase star PH',
                   drift='one on b,u; minus one on d', sb_su_sd_equal=True),
        attempts=[], agreements=[],
        notes=['All attempts, including exceptions and nonconvergence, are retained.',
               'Seconds are one execution, not benchmark medians.',
               'Total solver seconds include both positive-q seed and constrained refinement.',
               'Independent Sylvester verification time is not included in solver seconds.',
               'Residuals and agreement are not unconditional forward-error bounds.'],
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        output.write_text(json.dumps(report, indent=2))

    def announce(record):
        fields = {k: record[k] for k in ('s','method','status','q_seed') if k in record}
        if 'verification' in record:
            fields['residual'] = record['verification']['independent_sylvester_residual']
        if 'total_solver_seconds' in record:
            fields['total_solver_seconds'] = record['total_solver_seconds']
        if 'error' in record:
            fields['error'] = record['error']
        print(json.dumps(fields), flush=True)

    for s in sizes:
        target = make_model(3, s=s, q=0., lam=1/3, conservative=True)
        successful = {}
        record = dict(s=s, method='direct_projected_two_ADDA_steps')
        tick = time.perf_counter()
        try:
            U, X, info = newton_krylov(target, constrained=True, tol=1e-12, maxiter=60)
            record.update(status='converged' if info['converged'] else 'not_converged',
                          constrained_info=info, total_solver_seconds=info['seconds'],
                          verification=verify(target,U,X))
            if info['converged']:
                successful['direct'] = (U, X)
        except Exception as exc:
            record.update(status='exception', error=f'{type(exc).__name__}: {exc}',
                          total_solver_seconds=time.perf_counter()-tick)
        report['attempts'].append(record); save(); announce(record)

        last_seed = None
        for q_seed in (.01, .001):
            record = dict(s=s, method='positive_q_then_conservation', q_seed=q_seed)
            tick = time.perf_counter()
            try:
                regular = make_model(3,s=s,q=q_seed,lam=1/3,conservative=True)
                Uq, Xq, seed_info = newton_krylov(regular,tol=1e-12,maxiter=60)
                record['seed_info'] = seed_info
                record['seed_independent_residual'] = infnorm(regular.residual(Uq,Xq,method='syl'))
                if not seed_info['converged']:
                    record.update(status='seed_not_converged',total_solver_seconds=seed_info['seconds'])
                else:
                    last_seed = (Uq, Xq, seed_info['seconds'], q_seed)
                    Up, Xp = project_conservation(Uq,Xq)
                    record['projected_initial_residual'] = infnorm(target.residual(Up,Xp))
                    U, X, info = newton_krylov(target,constrained=True,initial=(Uq,Xq),
                                             tol=1e-12,maxiter=60)
                    record.update(status='converged' if info['converged'] else 'not_converged',
                                  constrained_info=info,
                                  total_solver_seconds=seed_info['seconds']+info['seconds'],
                                  verification=verify(target,U,X))
                    if info['converged']:
                        successful[f'q={q_seed:g}'] = (U,X)
            except Exception as exc:
                record.update(status='exception',error=f'{type(exc).__name__}: {exc}',
                              total_solver_seconds=time.perf_counter()-tick)
            report['attempts'].append(record); save(); announce(record)

        # A geometric continuation is only attempted if the requested positive-q
        # starts both fail at this size. Preserve the earlier failed attempts.
        if not any(k.startswith('q=') for k in successful) and last_seed is not None:
            seedU,seedX,cumulative,qprev = last_seed
            for q_seed in (1e-4,1e-5,1e-6):
                record=dict(s=s,method='geometric_positive_q_continuation',q_seed=q_seed,
                            previous_q=qprev)
                tick=time.perf_counter()
                try:
                    regular=make_model(3,s=s,q=q_seed,lam=1/3,conservative=True)
                    Uq,Xq,seed_info=newton_krylov(regular,initial=(seedU,seedX),tol=1e-12,maxiter=60)
                    cumulative += seed_info['seconds']
                    record['seed_info']=seed_info
                    if not seed_info['converged']:
                        record.update(status='seed_not_converged',total_solver_seconds=cumulative)
                    else:
                        seedU,seedX,qprev=Uq,Xq,q_seed
                        Up,Xp=project_conservation(Uq,Xq)
                        record['projected_initial_residual']=infnorm(target.residual(Up,Xp))
                        U,X,info=newton_krylov(target,constrained=True,initial=(Uq,Xq),tol=1e-12,maxiter=60)
                        record.update(status='converged' if info['converged'] else 'not_converged',
                                      constrained_info=info,total_solver_seconds=cumulative+info['seconds'],
                                      verification=verify(target,U,X))
                        if info['converged']:
                            successful[f'continued_q={q_seed:g}']=(U,X)
                except Exception as exc:
                    record.update(status='exception',error=f'{type(exc).__name__}: {exc}',
                                  total_solver_seconds=cumulative+time.perf_counter()-tick)
                report['attempts'].append(record);save();announce(record)
                if record['status']=='converged':
                    break

        keys=list(successful)
        for i,k1 in enumerate(keys):
            for k2 in keys[i+1:]:
                U1,X1=successful[k1];U2,X2=successful[k2]
                report['agreements'].append(dict(s=s,first=k1,second=k2,
                                                difference_inf=max(infnorm(U1-U2),infnorm(X1-X2))))
        save()
    print(f'RESULTS={output.resolve()}',flush=True)
    return report


def run_fluid_comparison(sizes, output):
    report = dict(
        experiment='Critical fluid ADDA versus conservation-constrained continuation',
        numpy_version=np.__version__, scipy_version=scipy.__version__,
        notes=[
            'The desired critical solution has X1=0 and U1=1 exactly.',
            'Each row-sum deviation is a rigorous lower bound on the corresponding induced-infinity forward error.',
            'The difference between two computed solutions is only agreement, not a certified forward error.',
            'No claim is made that the constrained output is an exact reference solution.',
            'All reported seconds are single-run wall times, not repeated benchmark medians.',
        ], comparisons=[])
    output.parent.mkdir(parents=True,exist_ok=True)
    for s in sizes:
        record=dict(s=s,lam=1/3,q=0.,conservative=True)
        target=make_model(3,s=s,q=0.,lam=1/3,conservative=True)
        continuation=None
        try:
            regular=make_model(3,s=s,q=.001,lam=1/3,conservative=True)
            Uq,Xq,seed=newton_krylov(regular,tol=1e-12,maxiter=60)
            Uc,Xc,ci=newton_krylov(target,constrained=True,initial=(Uq,Xq),tol=1e-12,maxiter=60)
            record['continuation']=dict(status='converged' if ci['converged'] else 'not_converged',
                                        seed_info=seed,constrained_info=ci,
                                        total_solver_seconds=seed['seconds']+ci['seconds'],
                                        verification=verify(target,Uc,Xc))
            if ci['converged']:
                continuation=(Uc,Xc)
        except Exception as exc:
            record['continuation']=dict(status='exception',error=f'{type(exc).__name__}: {exc}')
        tick=time.perf_counter()
        try:
            Uf,Xf,fi=fluid_embedding(target)
            metrics=verify(target,Uf,Xf)
            record['fluid']=dict(status='converged' if fi.get('converged') else 'not_converged',
                                 info=fi,verification=metrics,
                                 forward_error_lower_bound=max(metrics['x_rowsum_error'],
                                                               metrics['u_rowsum_error']))
            if continuation is not None:
                Uc,Xc=continuation
                record['solution_difference']=dict(
                    U_inf=infnorm(Uf-Uc),X_inf=infnorm(Xf-Xc),
                    pair_inf=max(infnorm(Uf-Uc),infnorm(Xf-Xc)))
        except Exception as exc:
            record['fluid']=dict(status='exception',error=f'{type(exc).__name__}: {exc}',
                                 seconds=time.perf_counter()-tick)
        report['comparisons'].append(record)
        output.write_text(json.dumps(report,indent=2))
        print(json.dumps(dict(s=s,fluid_status=record['fluid']['status'],
                              fluid_steps=record['fluid'].get('info',{}).get('steps'),
                              fluid_residual=record['fluid'].get('verification',{}).get('independent_sylvester_residual'),
                              forward_error_lower_bound=record['fluid'].get('forward_error_lower_bound'),
                              difference=record.get('solution_difference',{}).get('pair_inf'),
                              error=record['fluid'].get('error'))),flush=True)
    print(f'RESULTS={output.resolve()}',flush=True)
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--sizes',nargs='+',type=int,default=[9,15,30,60])
    parser.add_argument('--output',default='analysis/critical_continuation_results.json')
    parser.add_argument('--fluid-comparison',action='store_true')
    args=parser.parse_args()
    if args.fluid_comparison:
        run_fluid_comparison(args.sizes,Path(args.output))
    else:
        run(args.sizes,Path(args.output))
