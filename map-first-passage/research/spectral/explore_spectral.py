"""Independent checks of Perron constraints and the local spectral theorem.

Run from the study root with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
Uses supplied analytic residual/JVP; new calculations are kept separate.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as la
from scipy.optimize import root, brentq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments'))
sys.path.insert(0, str(ROOT / 'research' / 'src'))
from map_solvers import MAPModel, infnorm
from frozen_preconditioner import FrozenDerivativeInverse, frozen_direction
from perron_anchor import anchored_newton, perron_pair, WeightedConstraint, stationary, matrix_exponent


def mixed_model(q=0., rate=1., mu=(2.,2.,-1.)):
    Q = rate * (np.ones((3,3))*.5-np.eye(3)*1.5)
    return MAPModel(Q,Q.copy(),np.eye(3),np.array(mu),np.array([1.,0.,0.]),1,1,q,'exponential',1,'mixed3')


def derivative_matrices(model,U,X):
    kernel=model.kernel(X)
    size=model.s*model.m
    def apply(z):
        Y=z.reshape(model.s,model.m)
        return (model.H[:,None]*model.jvp(U,X,Y[model.m:],Y[:model.m],kernel)).ravel()
    J=np.column_stack([apply(e) for e in np.eye(size)])
    return J


def main():
    model=mixed_model()
    U,X,info=anchored_newton(model,known_kappa=0.,dense=True,tol=3e-15)
    if not info['converged']: raise RuntimeError('critical solution did not converge')
    J=derivative_matrices(model,U,X)
    pi=stationary(model.Q)
    A0=np.diag(model.mu)-model.B
    A2=np.diag(.5*model.sigma2)+model.B
    border=np.block([[model.Q,np.ones((3,1))],[pi[None,:],np.zeros((1,1))]])
    v=la.solve(border,np.r_[-A0@np.ones(3),0.])[:3]
    beta=float(pi@(A2@np.ones(3)+A0@v))
    c=WeightedConstraint(model,0.,np.ones(3))
    size=model.s*(model.m-1)
    D=np.column_stack([np.vstack(c.unpack_direction(e)[::-1]).ravel() for e in np.eye(size)])
    N=c.N
    # A particular first derivative satisfying differentiated Perron identities.
    r=-np.ones(2)-X@v[:2]
    z=v[2:]-U@v[:2]
    W0=np.vstack((np.diag(r),np.outer(z,np.ones(2)/2)))
    correction=la.lstsq(J@D,-J@W0.ravel())[0]
    W=(W0.ravel()+D@correction).reshape(3,2)
    E,V=W[:2],W[2:]
    result=dict(model='critical three-state Exp(1) model',
        thread_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS')},
        critical=dict(U=U.tolist(),X=X.tolist(),residual=infnorm(model.residual(U,X)),
            full_jacobian_singular_values=la.svdvals(J).tolist(),
            tangent_singular_values=la.svdvals(J@D).tolist(),
            hprime=v.tolist(),beta=beta,effective_variance=2*beta),
        theta_derivative=dict(dX=E.tolist(),dU=V.tolist(),full_J_times_derivative=infnorm(J@W.ravel()),
            differentiated_X_anchor_error=infnorm(E@np.ones(2)+X@v[:2]+np.ones(2)),
            differentiated_U_anchor_error=infnorm(V@np.ones(2)+U@v[:2]-v[2:]),
            pure_translation_error=infnorm(E+np.eye(2)),nonzero_dU=infnorm(V)),
        expansions=[],preconditioner_checks=[],weak_mixing=[],predictor_comparison=[],exact_rank_one_split=[])

    # Independent rank-one formula, using only two stationary/Poisson solves.
    ell=stationary(X)
    Er=-np.outer(np.ones(2)+X@v[:2],ell)
    Vr=np.outer(v[2:]-U@v[:2],ell)
    result['theta_derivative']['rank_one_formula_error']=max(infnorm(E-Er),infnorm(V-Vr))
    result['theta_derivative']['rank_one_singular_values']=la.svdvals(np.vstack((Er,Vr))).tolist()
    result['theta_derivative']['ladder_stationary']=ell.tolist()

    for q in (1e-3,1e-5,1e-7,1e-9,1e-11,1e-13):
        mq=mixed_model(q=q)
        theta,h,spec=perron_pair(mq,known_kappa=0.)
        Uq,Xq,qi=anchored_newton(mq,theta=theta,h=h,initial=(U,X),dense=True,tol=5e-15)
        if not qi['converged']: raise RuntimeError(f'q={q} did not converge')
        dq=np.vstack((Xq-X,Uq-U))
        rem=dq-theta*W
        result['expansions'].append(dict(q=q,theta=theta,
            theta_over_sqrt_q=theta/np.sqrt(q),predicted_theta_over_sqrt_q=1/np.sqrt(beta),
            derivative_error_inf=infnorm(dq/theta-W),
            first_order_remainder_inf=infnorm(rem),remainder_over_q=infnorm(rem)/q,
            finite_q_difference_singular_values=la.svdvals(dq).tolist(),
            residual=infnorm(mq.residual(Uq,Xq))))

        # The fast invariant pair has a fixed normalization, independent of q.
        # Its q-dependence is regular; all nonanalyticity is a separate rank-one term.
        ev, VV=la.eig(Xq)
        jf=int(np.argmin(ev.real)); sf=float(ev[jf].real)
        vf=VV[:,jf].real
        vf/=float(N[:,0]@vf)
        hf_d=Uq@vf
        basis_reg=np.column_stack((np.ones(2),vf))
        basis_true=np.column_stack((h[:2],vf))
        Xreg=basis_reg@np.diag([0.,sf])@la.inv(basis_reg)
        Ureg=np.column_stack((np.ones(1),hf_d))@la.inv(basis_reg)
        ellq=la.inv(basis_true)[0]
        factor=np.r_[-theta*h[:2]-Xreg@h[:2],h[2:]-Ureg@h[:2]]
        expected=np.outer(factor,ellq)
        actual=np.vstack((Xq-Xreg,Uq-Ureg))
        reg_increment=np.vstack((Xreg-X,Ureg-U))
        residual_expected=-q*np.outer(np.ones(3),la.inv(basis_reg)[0])
        result['exact_rank_one_split'].append(dict(q=q,theta=theta,
            total_difference_singular_values=la.svdvals(dq).tolist(),
            singular_part_singular_values=la.svdvals(actual).tolist(),
            exact_split_formula_error=infnorm(actual-expected),
            regular_part_difference_over_q=infnorm(reg_increment)/q,
            regular_part_residual_identity_error=infnorm(mq.residual(Ureg,Xreg)-residual_expected)))

    for q in (1e-2,1e-4,1e-6,1e-8,1e-10):
        mq=mixed_model(q=q)
        theta,h,_=perron_pair(mq,known_kappa=0.)
        row=dict(q=q,theta=theta,notes='Single-run wall times; no amortized speed claim.')
        for label,initial in [('critical_solution',(U,X)),
                              ('rank_one_predictor',(U+theta*Vr,X+theta*Er))]:
            uu,xx,ni=anchored_newton(mq,theta=theta,h=h,initial=initial,dense=True,tol=5e-15)
            row[label]=dict(converged=ni['converged'],steps=ni['newton_steps'],
                seconds=ni['seconds'],history=ni['history'],residual=infnorm(mq.residual(uu,xx)))
        result['predictor_comparison'].append(row)

    # General q: the frozen derivative preserves the weighted zero-sum subspace.
    rng=np.random.default_rng(20261204)
    for q in (0.,1e-9,.01):
        mq=mixed_model(q=q)
        theta,h,spec=perron_pair(mq,known_kappa=0.)
        Uq,Xq,qi=anchored_newton(mq,theta=theta,h=h,initial=(U,X),dense=True,tol=5e-15)
        coord=WeightedConstraint(mq,theta,h)
        inv=FrozenDerivativeInverse(mq.M0,mq.E,mq.sb,mq.su,Uq,Xq)
        G=rng.normal(size=(mq.s,mq.m-1))@coord.N.T
        dU,dX=inv.solve(G)
        inverse_res=frozen_direction(mq.M0,mq.E,mq.sb,mq.su,Uq,Xq,dU,dX)-G
        result['preconditioner_checks'].append(dict(q=q,theta=theta,
            rhs_anchor=infnorm(G@coord.hb),
            direction_anchor=max(infnorm(dX@coord.hb),infnorm(dU@coord.hb)),
            inverse_residual=infnorm(inverse_res)))

    # Direct algebraic verification of the full Doob/Esscher coordinate transform.
    mq=mixed_model(q=.013)
    theta,h,_=perron_pair(mq,known_kappa=0.)
    H=np.diag(h); Hb=np.diag(h[:2]); Hd=np.diag(h[2:]); Hi=np.diag(1/h)
    Y=np.array([[-.7,.3],[.2,-.4]])
    Vt=np.array([[.25,.4]])
    Xo=Hb@(Y-theta*np.eye(2))@la.inv(Hb)
    Uo=Hd@Vt@la.inv(Hb)
    P=np.vstack((np.eye(2),Vt))
    Ct=Hi@(mq.C+np.diag(theta*mq.mu+.5*theta*theta*mq.sigma2))@H
    Bt=Hi@mq.B@H/(1+theta)
    phit=(1+theta)*la.solve((1+theta)*np.eye(2)-Y,np.eye(2))
    Ft=(.5*mq.sigma2[:,None])*(P@Y@Y)-(mq.mu+mq.sigma2*theta)[:,None]*(P@Y)+Ct@P+Bt@P@phit
    equiv=mq.residual(Uo,Xo)-H@Ft@la.inv(Hb)
    result['tilt_identity']=dict(q=mq.q,theta=theta,
        algebraic_error=infnorm(equiv),tilted_generator_rowsum=infnorm((Ct+Bt)@np.ones(3)),
        tilted_drift=(mq.mu+mq.sigma2*theta).tolist())

    # The uniform conditioning claim requires a fixed fast spectral gap.
    p=np.array([-X[0,0],X[1,0],U[0,0]])
    for rate in (1.,.3,.1,.03,.01,.003,.001,.0003,.0001,.00003,.00001):
        mm=mixed_model(rate=rate)
        def unpack(a):
            a,b,u=a
            return np.array([[u,1-u]]),np.array([[-a,a],[b,-b]])
        def fun(a):
            uu,xx=unpack(a)
            return mm.residual(uu,xx)[:,0]
        def jac(a):
            uu,xx=unpack(a); ker=mm.kernel(xx)
            dirs=[(np.zeros((1,2)),np.array([[-1.,1.],[0.,0.]])),
                  (np.zeros((1,2)),np.array([[0.,0.],[1.,-1.]])),
                  (np.array([[1.,-1.]]),np.zeros((2,2)))]
            return np.column_stack([(mm.H[:,None]*mm.jvp(uu,xx,du,dx,ker))[:,0] for du,dx in dirs])
        rr=root(fun,p,jac=jac,tol=1e-11)
        p=rr.x
        uu,xx=unpack(p)
        JJ=derivative_matrices(mm,uu,xx)
        sv=la.svdvals(JJ@D)
        result['weak_mixing'].append(dict(rate=rate,parameters=p.tolist(),
            residual=infnorm(mm.residual(uu,xx)),fast_eigenvalue=float(-(p[0]+p[1])),
            restricted_sigma_min=float(sv[-1]),restricted_cond=float(sv[0]/sv[-1]),
            nonlinear_solver_success=bool(rr.success)))

    # Nonlinear spectral regularity for the non-Perron eigenvalue.
    ev,evectors=la.eig(X)
    j=int(np.argmin(ev.real)); lam=float(ev[j].real); vec=evectors[:,j].real
    hp=np.vstack((np.eye(2),U))@vec
    G=matrix_exponent(model,-lam)
    left=la.svd(G)[0][:,-1]
    Gprime=-(np.diag(model.mu-model.sigma2*lam)-model.B/(1-lam)**2)
    result['fast_nonlinear_root']=dict(lam=lam,
        G_singular_values=la.svdvals(G).tolist(),kernel_error=infnorm(G@hp),
        simple_root_slope=float(left@Gprime@hp),
        explanation='Nonzero slope and rank s-1 verify hypotheses of the restricted Jacobian theorem numerically.')

    # An irreducible CTMC with an exact nontrivial Jordan block at eigenvalue -3.
    # Identical local Levy dynamics commute with Q, giving a Hermite polynomial
    # formula for X independent of the nonlinear matrix solver.
    Qj=np.array([[-1.,1.,0.],[0.,-1.,1.],[4.,0.,-4.]])
    mj=MAPModel(Qj,Qj.copy(),np.eye(3),np.ones(3),np.ones(3),3,0,0.,'exponential',1,'jordan3')
    tj=brentq(lambda t:t*t*(.5+1/(1+t))-3,0.,4.,xtol=1e-15)
    xj=-tj
    deriv=1/(tj+1-1/(1+tj)**2)
    bb=-(xj+3*deriv)/9
    aa=deriv+6*bb
    Xj=aa*Qj+bb*(Qj@Qj)
    Uj=np.zeros((0,3))
    Jj=derivative_matrices(mj,Uj,Xj)
    cj=WeightedConstraint(mj,0.,np.ones(3))
    Dj=np.column_stack([np.vstack(cj.unpack_direction(e)[::-1]).ravel() for e in np.eye(6)])
    svj=la.svdvals(Jj@Dj)
    result['jordan_model']=dict(Q=Qj.tolist(),exact_Q_eigenvalues=[0.,-3.,-3.],
        Q_plus_3I_singular_values=la.svdvals(Qj+3*np.eye(3)).tolist(),
        theta_fast=tj,polynomial_coefficients=[aa,bb],X=Xj.tolist(),
        residual=infnorm(mj.residual(Uj,Xj)),
        X_minus_fast_eigenvalue_singular_values=la.svdvals(Xj-xj*np.eye(3)).tolist(),
        full_sigma_min=float(la.svdvals(Jj)[-1]),restricted_sigma_min=float(svj[-1]),
        restricted_cond=float(svj[0]/svj[-1]),
        comment='Fast eigenvalue is defective (geometric multiplicity 1, algebraic multiplicity 2); theorem 4b applies, theorem 4 does not.')

    path=Path(__file__).with_name('spectral_validation.json')
    path.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ('critical','theta_derivative','preconditioner_checks','tilt_identity','fast_nonlinear_root')},indent=2))
    print('expansions',json.dumps(result['expansions'],indent=2))
    print('weak_mixing',json.dumps(result['weak_mixing'],indent=2))
    print('exact_rank_one_split',json.dumps(result['exact_rank_one_split'],indent=2))
    print('jordan_model',json.dumps(result['jordan_model'],indent=2))


if __name__=='__main__':
    main()
