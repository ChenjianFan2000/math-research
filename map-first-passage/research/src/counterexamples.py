"""Falsification experiments: heavy tails, naive roots, gap dependence,
and unjustified PH mixtures. No favorable failures are removed.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import json,sys
from pathlib import Path
import numpy as np
import scipy.linalg as la
import mpmath as mp
from perron_anchor import *
from run_anchor_experiments import critical_three
OUT=Path(__file__).resolve().parents[1]/'results'


def naive_root_test():
    report=[]
    for q in [1e-4,1e-8,1e-12,1e-16,1e-20,1e-28]:
        model=critical_three(q)
        t,h,info=perron_pair(model,known_kappa=0.)
        r=dict(q=q,stable_theta=t,stable_info=info)
        try:
            td,hd,id=perron_pair(model,method='direct')
            r.update(direct_theta=td,relative_disagreement=abs(td-t)/t,direct_info=id)
        except Exception as exc:r['error']=repr(exc)
        report.append(r)
    return report


def heavy_tail_test():
    # Compound-Poisson downward Pareto(alpha=3/2,min=1), rate=1;
    # drift=E[J]=3, Brownian variance=1. Q=(0), q>0.
    mp.mp.dps=90;a=mp.mpf('1.5');mean=a/(a-1)
    coeff=a*mp.gamma(-a)
    def k(t):
        return t*t/2+mean*t+a*t**a*mp.gammainc(-a,t,mp.inf)-1
    rows=[]
    for qs in ['1e-4','1e-6','1e-8','1e-10','1e-12','1e-16','1e-20']:
        q=mp.mpf(qs);guess=(q/coeff)**(1/a)
        t=mp.findroot(lambda x:k(x)-q,(guess*.9,guess*1.1),tol=mp.mpf('1e-80'))
        rows.append(dict(q=float(q),theta=float(t),theta_asymptotic=float(guess),
            relative_asymptotic_error=float(abs(t-guess)/t),
            theta_over_sqrt_q=float(t/mp.sqrt(q)),residual=mp.nstr(abs(k(t)-q),8)))
    for i in range(1,len(rows)):
        rows[i]['log_slope']=float(np.log(rows[i]['theta']/rows[i-1]['theta'])/np.log(rows[i]['q']/rows[i-1]['q']))
    return dict(alpha=1.5,mean=3,variance='infinite',asymptotic_coefficient=float(coeff),
        expected_q_exponent=2/3,rows=rows)


def small_gap_test():
    rows=[];prev=None
    for eps in [1.,.1,.01,.001,.0001,.00001]:
        model=critical_three(0.)
        model.Q*=eps;model.Qbar*=eps;model.__post_init__()
        r=dict(epsilon=eps)
        try:
            U,X,info=anchored_newton(model,known_kappa=0.,initial=prev,dense=True,tol=1e-13,maxiter=100)
            if info['converged']:prev=(U,X)
            r.update(converged=info['converged'],newton_steps=info['newton_steps'],residual=infnorm(model.residual(U,X)),
                condition=jacobian_condition(model,U,X,0.,np.ones(3)),U=U.tolist(),X=X.tolist())
        except Exception as exc:r['error']=repr(exc)
        rows.append(r)
    return rows


def erlang_test():
    # Erlang-2 density f(x)=x exp(-x) increases initially: f'(0)=1.
    # Any finite positive exponential mixture has f'(0)=-sum w_i beta_i^2<0.
    T=np.array([[-1.,1.],[0.,-1.]])
    alpha=np.array([1.,0.]);t=-T@np.ones(2)
    return dict(T=T.tolist(),alpha=alpha.tolist(),density_at_zero=float(alpha@t),
        density_derivative_at_zero=float(alpha@T@t),
        reason='Positive exponential mixtures have strictly positive density at 0 and strictly negative initial derivative; Erlang-2 has 0 and +1.')


def spectral_budget_test():
    # Small q, initial Perron theta from ordinary eig, then exact weighted
    # constraints. This demonstrates that inaccurate anchors contaminate output.
    from run_anchor_experiments import mp_reference,mp_error
    rows=[]
    for q in [1e-8,1e-12,1e-16]:
        model=critical_three(q);Ur,Xr,_,_,_=mp_reference(str(q))
        td,hd,info=perron_pair(model,method='direct')
        U,X,sol=anchored_newton(model,theta=td,h=hd,dense=True,tol=1e-13)
        rows.append(dict(q=q,direct_theta=td,converged=sol['converged'],
            forward_error=mp_error(U,X,Ur,Xr),residual=infnorm(model.residual(U,X)),
            spectral_eigen_residual=info['eigen_residual']))
    return rows


def wrong_conservation_branch():
    model=MAPModel(np.zeros((1,1)),np.zeros((1,1)),np.array([[2.]]),
        np.array([1.]),np.array([1.]),1,0,0.,'exponential',1,'negative_drift_scalar')
    U,X,info=anchored_newton(model,tol=1e-13)
    exact=-(np.sqrt(17)-3)/2
    return dict(kappa=-1.,false_conservative_X=0.,
        false_branch_residual=infnorm(model.residual(np.empty((0,1)),np.zeros((1,1)))),
        true_X=float(X[0,0]),closed_form_X=float(exact),
        true_error=abs(float(X[0,0])-exact),newton_steps=info['newton_steps'],
        theta=info['theta'],true_hitting_probability_at_level1=float(np.exp(X[0,0])),
        false_hitting_probability_at_level1=1.)


def main():
    result=dict(naive_eigen_roots=naive_root_test(),heavy_tail=heavy_tail_test(),
        small_gap=small_gap_test(),erlang_not_hyperexponential=erlang_test(),
        inaccurate_anchor=spectral_budget_test(),wrong_conservation_branch=wrong_conservation_branch())
    (OUT/'counterexamples.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
