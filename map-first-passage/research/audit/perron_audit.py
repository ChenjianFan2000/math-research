"""Independent checks of the new Perron-anchor research implementation."""
import json, sys, warnings
from pathlib import Path
import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments'))
sys.path.insert(0,str(ROOT/'research/src'))
LEGACY='--legacy' in sys.argv
if LEGACY:
    from perron_anchor_before_bracket_repair import perron_pair, matrix_exponent, WeightedConstraint
else:
    from perron_anchor import perron_pair, matrix_exponent, WeightedConstraint
from map_solvers import MAPModel, make_model, newton_krylov, infnorm
from frozen_preconditioner import FrozenDerivativeInverse


def direct_theta(mo):
    def fun(t):return float(la.eigvals(matrix_exponent(mo,t)).real.max()-mo.q)
    hi=1.
    for k in range(60):
        if fun(hi)>0:break
        hi*=2
    else:raise RuntimeError('No direct bracket')
    lo=0. if mo.q>0 else 1e-10
    return brentq(fun,lo,hi,xtol=1e-14,rtol=4*np.finfo(float).eps)


def main():
    rng=np.random.default_rng(2026120442)
    trials=[]; failures=[]
    for seed in range(500):
        n=3 if seed<250 else 6;sb=su=n//3
        rates=10**rng.uniform(-2,1,(n,n));np.fill_diagonal(rates,0.)
        Q=rates-np.diag(rates.sum(1));Boff=rates*rng.uniform(0,1,(n,n))
        B=Boff+np.diag(10**rng.uniform(-2,1,n))
        mu=np.r_[rng.uniform(-3,3,sb),10**rng.uniform(-2,1,su),-10**rng.uniform(-2,1,n-sb-su)]
        sigma=np.r_[10**rng.uniform(-2,1,sb),np.zeros(n-sb)]
        q=10**rng.uniform(-6,2)
        mo=MAPModel(Q,Q-Boff,B,mu,sigma,sb,su,q,'exponential',1,f'anchor_audit_{seed}')
        td=direct_theta(mo)
        try:
            ts,h,inf=perron_pair(mo)
            rel=abs(ts-td)/max(td,1e-15)
            row={'seed':seed,'s':n,'q':q,'theta_stable':ts,'theta_direct':td,'relative_difference':rel,
                 'eigen_residual':inf['eigen_residual'],'h_dynamic_range':inf['h_dynamic_range'],
                 'method':inf.get('method'),'fallback_reason':inf.get('fallback_reason'),
                 'spectral_info':inf}
            if rel>1e-6 or inf['eigen_residual']>1e-7*max(1,q):
                row['model']={'Q':Q.tolist(),'Qbar':(Q-Boff).tolist(),'B':B.tolist(),'mu':mu.tolist(),'sigma2':sigma.tolist()}
                failures.append(row)
        except Exception as exc:
            row={'seed':seed,'s':n,'q':q,'theta_direct':td,'error':str(exc),
                 'model':{'Q':Q.tolist(),'Qbar':(Q-Boff).tolist(),'B':B.tolist(),'mu':mu.tolist(),'sigma2':sigma.tolist()}}
            failures.append(row)
        trials.append({k:v for k,v in row.items() if k!='model'})
    # Full matrix identity and exact restricted frozen inverse at a regular q.
    mo=make_model(3,9,q=.01,lam=.3,conservative=True)
    theta,h,info=perron_pair(mo)
    U,X,ni=newton_krylov(mo,tol=1e-13)
    c=WeightedConstraint(mo,theta,h);U,X=c.project(U,X)
    Ghat=rng.normal(size=(mo.s,mo.m-1));G=Ghat@c.N.T
    inv=FrozenDerivativeInverse(mo.M0,mo.E,mo.sb,mo.su,U,X)
    V,E=inv.solve(G)
    P=np.vstack((np.eye(mo.m),U));Z=np.vstack((np.zeros((mo.m,mo.m)),V))
    L0=((mo.sigma2/2)[:,None]*(P@(X@E+E@X))-mo.mu[:,None]*(Z@X+P@E)+mo.C@Z)/mo.H[:,None]
    identity=mo.residual(U,X)@h[:mo.m]-(matrix_exponent(mo,theta)-mo.q*np.eye(mo.s))@h
    tangent_error=max(infnorm(E@h[:mo.m]),infnorm(V@h[:mo.m]))
    out={'implementation':'before_bracket_repair' if LEGACY else 'current_auto',
         'count':len(trials),'failures':failures,'trials':trials,
         'weighted_identity_error':infnorm(identity),'frozen_inverse_tangent_error':tangent_error,
         'frozen_inverse_reduced_residual':infnorm(L0@c.N-Ghat)/infnorm(Ghat)}
    outname='perron_legacy_reproduction_results.json' if LEGACY else 'perron_audit_results.json'
    (Path(__file__).parent/outname).write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k not in ['trials','failures']},indent=2))
    print('failures',len(failures))
    print(json.dumps(failures[:3],indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore');main()
