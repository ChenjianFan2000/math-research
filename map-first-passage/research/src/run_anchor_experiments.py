"""Reproducible tests of Perron anchoring; all failures retained.
Run from project root, with single-thread BLAS:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python research/src/run_anchor_experiments.py
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json,time,platform,traceback
from pathlib import Path
import numpy as np
import scipy,scipy.linalg as la
import mpmath as mp
from perron_anchor import *
from map_solvers import make_model,fluid_embedding,newton_krylov,fixed_point
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results';OUT.mkdir(exist_ok=True,parents=True)


def critical_three(q=0.,kind='exponential'):
    Q=np.full((3,3),.5);np.fill_diagonal(Q,-1.)
    B=np.eye(3)
    return MAPModel(Q,Q.copy(),B,np.array([2.,2.,-1.]),np.array([1.,0.,0.]),1,1,q,kind,10,'critical_three')


def mp_reference(qstr):
    mp.mp.dps=100
    q=mp.mpf(qstr);n=3
    Q=mp.matrix([[-1,mp.mpf('.5'),mp.mpf('.5')],[mp.mpf('.5'),-1,mp.mpf('.5')],[mp.mpf('.5'),mp.mpf('.5'),-1]])
    mu=mp.matrix([2,2,-1]);D=mp.diag([mp.mpf('.5'),0,0]);I=mp.eye(3)
    A0=mp.diag([1,1,-2]);pi=mp.matrix([[mp.mpf(1)/3]*3])
    one=mp.matrix([1,1,1])
    def perron_eval(t):
        A2=D+I/(1+t);A=A0+t*A2
        M=mp.matrix(4,4);b=mp.matrix(4,1)
        top=Q+t*A-q*I
        for i in range(3):
            b[i]=-(A*one)[i]
            for j in range(3):M[i,j]=top[i,j]
            M[i,3]=-1;M[3,i]=pi[i]
        v0=mp.lu_solve(M,b);v=mp.matrix(list(v0)[:3])
        beta=(pi*(A2*one+A*v))[0]
        return t*t*beta-q,v
    if q==0:theta=mp.mpf(0);h=one
    else:
        guess=mp.sqrt(q/mp.mpf('2.5'))
        theta=mp.findroot(lambda t:perron_eval(t)[0],(guess/2,guess*2),tol=mp.mpf('1e-95'))
        h=one+theta*perron_eval(theta)[1]
    h1,h2,h3=list(h)
    def matrices(a,b,u):
        X=mp.matrix([[-theta-a*h2/h1,a],[b,-theta-b*h1/h2]])
        U=mp.matrix([[u,(h3-u*h1)/h2]])
        return U,X
    def equations(a,b,u):
        U,X=matrices(a,b,u)
        P=mp.matrix([[1,0],[0,1],[U[0,0],U[0,1]]])
        R=D*P*X*X-mp.diag([2,2,-1])*P*X+(Q-I-q*I)*P+P*(mp.eye(2)-X)**-1
        return R[0,0],R[1,0],R[2,0]
    a,b,u=mp.findroot(equations,(mp.mpf('.377'),mp.mpf('.525'),mp.mpf('.547')),tol=mp.mpf('1e-90'),maxsteps=100)
    U,X=matrices(a,b,u)
    return U,X,theta,h,dict(q=qstr,theta=mp.nstr(theta,90),h=[mp.nstr(v,90) for v in h],
        U=[[mp.nstr(U[i,j],90) for j in range(2)] for i in range(1)],
        X=[[mp.nstr(X[i,j],90) for j in range(2)] for i in range(2)],
        reduced_residual=mp.nstr(max(abs(v) for v in equations(a,b,u)),10),dps=100)


def mp_error(U,X,Ur,Xr):
    # Compare float entries with a 100-digit reference before any rounding.
    return float(max([sum(abs(mp.mpf(float(U[i,j]))-Ur[i,j]) for j in range(U.shape[1])) for i in range(U.shape[0])]+[sum(abs(mp.mpf(float(X[i,j]))-Xr[i,j]) for j in range(X.shape[1])) for i in range(X.shape[0])]))


def short_info(info):
    return {k:v for k,v in info.items() if k not in ('seed_info',)}


def verification(model,U,X,theta,h):
    return dict(residual=infnorm(model.residual(U,X)),
        independent_residual=infnorm(model.residual(U,X,method='syl')) if model.kind!='point' else None,
        weighted_constraint_error=max(infnorm(X@h[:model.m]+theta*h[:model.m]),infnorm(U@h[:model.m]-h[model.m:])),
        **model.structure(U,X))


def high_precision_suite():
    result=dict(description='100-digit independent constrained rational equations, original three-state critical model',cases=[])
    solutions={}
    for qstr in ['0','1e-2','1e-6','1e-12','1e-20','1e-28']:
        model=critical_three(float(qstr));theta,h,pinfo=perron_pair(model,known_kappa=0.)
        Ur,Xr,tr,hr,ref=mp_reference(qstr)
        record=dict(q=float(qstr),reference=ref,spectral=pinfo,theta=float(theta),
            theta_abs_error=float(abs(mp.mpf(float(theta))-tr)),
            theta_rel_error=float(abs(mp.mpf(float(theta))-tr)/abs(tr)) if tr else 0.,methods={})
        for name,run in [
            ('full_newton',lambda:newton_krylov(model,dense=True,tol=1e-13,maxiter=100)),
            ('fluid_embedding',lambda:fluid_embedding(model)),
            ('anchored_newton',lambda:anchored_newton(model,known_kappa=0.,dense=True,tol=1e-13))]:
            try:
                U,X,info=run()
                r=dict(info=short_info(info),verification=verification(model,U,X,theta,h),forward_error=mp_error(U,X,Ur,Xr))
                record['methods'][name]=r
                solutions[f'q{qstr}_{name}_U']=U;solutions[f'q{qstr}_{name}_X']=X
                if name=='anchored_newton':record['condition']=jacobian_condition(model,U,X,theta,h)
            except Exception as e:record['methods'][name]=dict(error=repr(e))
        result['cases'].append(record)
        print('high_precision',qstr,[(k,v.get('forward_error')) for k,v in record['methods'].items()],flush=True)
        (OUT/'high_precision.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(OUT/'high_precision_solutions.npz',**solutions)
    return result


def q_sweep():
    report=dict(description='Fixed critical 9-state star model, common positive-q seed reused; timings exclude seed, include target spectral setup',cases=[])
    seed=make_model(s=9,q=1e-3,lam=1/3,conservative=True)
    Ui,Xi,info=newton_krylov(seed,tol=1e-13)
    report['shared_seed']=info
    solutions={}
    for q in [1e-2,1e-4,1e-6,1e-8,1e-10,1e-12,1e-16,1e-20,1e-24,0.]:
        model=make_model(s=9,q=q,lam=1/3,conservative=True)
        theta,h,spectral=perron_pair(model,known_kappa=0.)
        record=dict(q=q,theta=theta,spectral=spectral,methods={})
        anchor=None
        for name,run in [('full_newton',lambda:newton_krylov(model,initial=(Ui,Xi),tol=1e-13,maxiter=100)),
                         ('fluid_embedding',lambda:fluid_embedding(model)),
                         ('anchored_newton',lambda:anchored_newton(model,known_kappa=0.,initial=(Ui,Xi),tol=1e-13))]:
            try:
                U,X,ri=run();record['methods'][name]=dict(info=short_info(ri),verification=verification(model,U,X,theta,h))
                solutions[f'q{q}_{name}_U']=U;solutions[f'q{q}_{name}_X']=X
                if name=='anchored_newton':anchor=(U,X);record['condition']=jacobian_condition(model,U,X,theta,h)
            except Exception as exc:record['methods'][name]=dict(error=repr(exc))
        if anchor:
            for name in record['methods']:
                if 'error' not in record['methods'][name]:
                    U=solutions[f'q{q}_{name}_U'];X=solutions[f'q{q}_{name}_X']
                    record['methods'][name]['agreement_with_anchor']=max(infnorm(U-anchor[0]),infnorm(X-anchor[1]))
        report['cases'].append(record)
        (OUT/'q_sweep.json').write_text(json.dumps(report,indent=2))
        print('q_sweep',q,{k:v.get('info',{}).get('newton_steps') for k,v in record['methods'].items()},record.get('condition'),flush=True)
    np.savez_compressed(OUT/'q_sweep_solutions.npz',**solutions)


def size_and_regime_suite():
    report=dict(description='Scales, drift signs, jump laws, printed subgenerator models, and one-column exact solution',cases=[])
    models=[]
    for s in [15,30,60]:
        for q in [1e-6,1e-12,0.]:models.append((make_model(s=s,q=q,lam=1/3,conservative=True),0.))
    for kind in ['exponential','point','star']:
        for lam in [.1,1/3,.6]:
            for q in [.01,0.]:models.append((make_model(s=9,q=q,lam=lam,conservative=True,kind=kind),0. if lam==1/3 else None))
    models.append((make_model(s=15,q=.01,lam=.1,conservative=False),None))
    # m=1 mixed fluid model from attachment's exact normalization counterexample.
    Q=np.array([[-1.,1.],[1.,-1.]])
    models.append((MAPModel(Q,Q.copy(),np.zeros((2,2)),np.array([1.,-2.]),np.zeros(2),0,1,.1,'exponential',1,'two_state_exact'),None))
    for i,(model,known) in enumerate(models):
        record=dict(index=i,name=model.name,s=model.s,m=model.m,q=model.q,kind=model.kind,lam=float(model.B[0,0]))
        try:
            U,X,info=anchored_newton(model,known_kappa=known,tol=1e-12,maxiter=80)
            th=info['theta'];h=np.array(info['h'])
            record.update(info=short_info(info),verification=verification(model,U,X,th,h))
            if model.kind!='point':
                Uf,Xf,fi=fluid_embedding(model)
                record['fluid_agreement']=max(infnorm(U-Uf),infnorm(X-Xf))
                record['fluid_verification']=verification(model,Uf,Xf,th,h)
            if model.name=='two_state_exact':
                record['exact_error']=max(infnorm(U-np.array([[.4]])),infnorm(X-np.array([[-.7]])))
                record['U']=U.tolist();record['X']=X.tolist()
        except Exception as exc:record.update(error=repr(exc),traceback=traceback.format_exc())
        report['cases'].append(record)
        (OUT/'regimes.json').write_text(json.dumps(report,indent=2))
        print('regime',i,record['name'],model.q,record.get('error',record.get('info',{}).get('converged')),flush=True)


def random_suite():
    report=dict(description='Thirty fixed-seed mixed models, positive/critical/negative drift; no favorable case selection',cases=[])
    for seed in range(30):
        rng=np.random.default_rng(2026120400+seed)
        s=6;sb=su=sd=2;m=4
        off=rng.uniform(.03,.5,(s,s));np.fill_diagonal(off,0.)
        Q=off-np.diag(off.sum(1));pi=stationary(Q)
        sig=np.r_[rng.uniform(.4,2.,sb),np.zeros(s-sb)]
        mu=np.r_[rng.uniform(.3,2.,m),-rng.uniform(.3,1.5,sd)]
        # Force positive raw average before constructing jumps, without changing
        # drift-state classification. Each group cycles three mean drift regimes.
        if pi@mu<.2:mu[:m]+=(.2-pi@mu)/pi[:m].sum()
        transition_jumps=rng.uniform(.0,.4,(s,s))*off
        np.fill_diagonal(transition_jumps,0.)
        raw=pi@mu-float(pi@transition_jumps@np.ones(s))
        if raw<.1:mu[:m]+=(.1-raw)/pi[:m].sum();raw=.1
        regime=['positive','critical','negative'][seed%3]
        target=[.08,0.,-.08][seed%3]
        intensity=raw-target
        B=transition_jumps+intensity*np.eye(s)
        Qbar=Q-transition_jumps
        q=[0.,1e-4,1e-12][(seed//3)%3]
        kind=['star','exponential','point'][(seed//9)%3]
        model=MAPModel(Q,Qbar,B,mu,sig,sb,su,q,kind,10,f'random_{seed}_{regime}')
        record=dict(seed=2026120400+seed,name=model.name,s=s,q=q,kind=kind,regime=regime,
            target_kappa=target,computed_kappa=float(pi@(mu-B@np.ones(s))))
        try:
            U,X,info=anchored_newton(model,known_kappa=0. if regime=='critical' else None,tol=1e-12,maxiter=80)
            th=info['theta'];h=np.array(info['h'])
            record.update(info=short_info(info),verification=verification(model,U,X,th,h))
            if kind!='point':
                Uf,Xf,fi=fluid_embedding(model)
                record['fluid_agreement']=max(infnorm(U-Uf),infnorm(X-Xf))
                record['fluid_residual']=infnorm(model.residual(Uf,Xf,method='syl'))
        except Exception as exc:record.update(error=repr(exc),traceback=traceback.format_exc())
        report['cases'].append(record)
        (OUT/'random_anchor.json').write_text(json.dumps(report,indent=2))
        print('random',seed,regime,q,kind,record.get('error',record.get('info',{}).get('converged')),flush=True)


def main():
    (OUT/'environment.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),threads={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']},seed_base=2026120400),indent=2))
    requested=sys.argv[1:] or ['precision','sweep','regimes','random']
    if 'precision' in requested:high_precision_suite()
    if 'sweep' in requested:q_sweep()
    if 'regimes' in requested:size_and_regime_suite()
    if 'random' in requested:random_suite()
if __name__=='__main__':main()
