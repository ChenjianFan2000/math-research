"""Independent global sign guard for the conservative MAP Schur scalar.

This verifies a suggested repair; it does not edit the main solver.
In exact arithmetic, h<=0 or a singular border cannot occur below the
positive Perron root, since -(K(theta)-qI) is then a nonsingular M-matrix.
With h>0, Collatz-Wielandt gives the sign of the spectral abscissa from
(K(theta)-qI)h = value*1.
"""
from __future__ import annotations
import json,sys,warnings
from pathlib import Path
import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/src'))
from perron_anchor import scalar_kernel,stationary,matrix_exponent
from map_solvers import MAPModel


def sign_guard_pair(model,known_kappa=None):
    n,q=model.s,model.q;pi=stationary(model.Q)
    mean=scalar_kernel(model,0.)[3]
    A0=np.diag(model.mu)-mean*model.B
    kappa=float(np.longdouble(pi)@(np.longdouble(A0)@np.ones(n,dtype=np.longdouble)))
    if known_kappa is not None:kappa=float(known_kappa)
    calls=0;guards=0
    def evaluate(theta):
        nonlocal calls
        calls+=1
        d2=scalar_kernel(model,theta)[2]
        A2=np.diag(.5*model.sigma2)+d2*model.B;A=A0+theta*A2
        M=np.empty((n+1,n+1));M[:n,:n]=model.Q+theta*A-q*np.eye(n)
        M[:n,n]=-1.;M[n,:n]=pi;M[n,n]=0.
        v=la.solve(M,np.r_[-A@np.ones(n),0.],check_finite=False)[:n]
        b=float(pi@(A2@np.ones(n)+A@v))
        raw=theta*(kappa+theta*b)-q
        if q==0:raw=kappa+theta*b
        return raw,1+theta*v,b
    def signed(theta):
        nonlocal guards
        try:
            value,h,b=evaluate(theta)
            if np.min(h)>0:return value
            guards+=1
            return max(abs(value),q,1e-300)
        except la.LinAlgError:
            guards+=1;return max(q,1.)
    if q==0 and kappa>=0:return 0.,np.ones(n),{'calls':0,'guards':0}
    b0=evaluate(0.)[2]
    rad=np.sqrt(kappa*kappa+4*max(b0,1e-15)*q)
    guess=2*q/(rad+kappa) if kappa>=0 else (rad-kappa)/(2*max(b0,1e-15))
    upper=max(2*guess,1e-12)
    for k in range(80):
        if signed(upper)>0:break
        upper*=2
    else:raise RuntimeError('No guarded bracket')
    theta=brentq(signed,0.,upper,xtol=1e-300,rtol=4*np.finfo(float).eps,maxiter=300)
    value,h,_=evaluate(theta)
    if np.min(h)<=0:raise RuntimeError('Nonpositive root vector')
    return theta,h,{'calls':calls,'guards':guards,'scalar_residual':value,
                   'eigen_residual':float(la.norm((matrix_exponent(model,theta)-q*np.eye(n))@h,np.inf))}


def main():
    rng=np.random.default_rng(2026120442)
    old=json.loads((Path(__file__).parent/'perron_stable_only_failures.json').read_text())
    trials=[];fail=[]
    for seed in range(500):
        n=3 if seed<250 else 6;sb=su=n//3
        rates=10**rng.uniform(-2,1,(n,n));np.fill_diagonal(rates,0.)
        Q=rates-np.diag(rates.sum(1));Boff=rates*rng.uniform(0,1,(n,n))
        B=Boff+np.diag(10**rng.uniform(-2,1,n))
        mu=np.r_[rng.uniform(-3,3,sb),10**rng.uniform(-2,1,su),-10**rng.uniform(-2,1,n-sb-su)]
        sigma=np.r_[10**rng.uniform(-2,1,sb),np.zeros(n-sb)];q=10**rng.uniform(-6,2)
        mo=MAPModel(Q,Q-Boff,B,mu,sigma,sb,su,q,'exponential',1,f'guard_{seed}')
        td=old['trials'][seed]['theta_direct']
        try:
            theta,h,info=sign_guard_pair(mo)
            row={'seed':seed,'theta':theta,'relative_difference':abs(theta-td)/td,**info}
            if row['relative_difference']>1e-6 or info['eigen_residual']>1e-7*max(1.,q):fail.append(row)
        except Exception as exc:
            row={'seed':seed,'error':str(exc)};fail.append(row)
        trials.append(row)
    out={'count':len(trials),'failures':fail,'trials':trials}
    (Path(__file__).parent/'schur_sign_guard_results.json').write_text(json.dumps(out,indent=2))
    print('failures',len(fail));print(json.dumps(fail[:5],indent=2))
    print('maxrel',max(x.get('relative_difference',0) for x in trials))
    print('guards used',sum(x.get('guards',0)>0 for x in trials))

if __name__=='__main__':
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore');main()
