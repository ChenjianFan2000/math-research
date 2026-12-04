"""Perron-anchored first-passage Newton solver, research implementation.

Works with the supplied MAPModel and its star/exp/point common jump laws.
This code does not alter the supplied baseline. BLAS threads should be one.
The stable scalar reduction requires a conservative irreducible Q. For a
subgenerator use the direct eigenvalue root, which is not the critical path.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, gmres

BASE = Path(__file__).resolve().parents[2] / 'experiments'
sys.path.insert(0, str(BASE))
from map_solvers import MAPModel, adda_lqme, newton_krylov, infnorm
from frozen_preconditioner import FrozenDerivativeInverse


def stationary(Q):
    n = len(Q)
    A = Q.T.copy(); A[-1] = 1.
    b = np.zeros(n); b[-1] = 1.
    return la.solve(A, b, check_finite=False)


def scalar_kernel(model, theta):
    """Return f(-theta), stable divided differences d1,d2, and mean.

    d1=(f(-theta)-1)/theta; d2=(f(-theta)-1+mean*theta)/theta**2.
    For PH these are evaluated as resolvent products, with no small differences.
    """
    if model.kind in ('star', 'exponential'):
        T, alpha = model.T, model.alpha
        ones = np.ones(len(T))
        meanvec = la.solve(-T, ones, check_finite=False)
        z = la.solve(theta*np.eye(len(T))-T, ones, check_finite=False)
        d1 = -float(alpha @ z)
        d2 = float(alpha @ la.solve(theta*np.eye(len(T))-T, meanvec, check_finite=False))
        f = float(alpha @ la.solve(theta*np.eye(len(T))-T, -T @ ones, check_finite=False))
        return f, d1, d2, float(alpha @ meanvec)
    if model.kind == 'point':
        if abs(theta) < .02:
            # Entire power series. 12 terms safely exceed float64 precision here.
            term, d2 = .5, .5
            for k in range(1, 13):
                term *= -theta/(k+2)
                d2 += term
            d1 = -1+theta*d2
        else:
            d1 = float(np.expm1(-theta)/theta)
            d2 = (d1+1)/theta
        return float(np.exp(-theta)), d1, d2, 1.
    raise ValueError(model.kind)


def matrix_exponent(model, theta, killing=False):
    f, d1, d2, mean = scalar_kernel(model, theta)
    # Build via divided differences to avoid cancellation of jumps at theta=0.
    A = np.diag(model.mu + .5*model.sigma2*theta) + d1*model.B
    K = model.Q + theta*A
    return K-model.q*np.eye(model.s) if killing else K


def _perron_pair(model, known_kappa=None, method='stable'):
    """Find rightmost nonnegative theta with K(theta)h=q h, normalized pi h=1.

    known_kappa can specify an analytically known exact asymptotic drift (e.g.
    zero in a deliberately critical rational model). It is never inferred by
    rounding an arbitrary small measured drift to zero.
    """
    t0 = time.perf_counter()
    n, q = model.s, model.q
    conservative = np.max(abs(model.Q.sum(1))) < 1e-12
    if conservative and method == 'stable':
        pi = stationary(model.Q)
        _, _, _, mean = scalar_kernel(model, 0.)
        A0 = np.diag(model.mu)-mean*model.B
        kappa_computed = float(np.longdouble(pi) @ (np.longdouble(A0) @ np.ones(n, dtype=np.longdouble)))
        kappa = kappa_computed if known_kappa is None else float(known_kappa)
        calls = [0]
        def evaluate(theta, detail=False):
            calls[0] += 1
            _, d1, d2, _ = scalar_kernel(model, theta)
            A2 = np.diag(.5*model.sigma2) + d2*model.B
            A = A0 + theta*A2
            # v has no stationary component. The extra scalar is eliminated.
            M = np.empty((n+1,n+1))
            M[:n,:n] = model.Q+theta*A-q*np.eye(n)
            M[:n,n] = -1.; M[n,:n] = pi; M[n,n] = 0.
            rhs = np.r_[-A@np.ones(n),0.]
            sol = la.solve(M,rhs,check_finite=False)
            v = sol[:n]
            b = float(pi @ (A2@np.ones(n)+A@v))
            value = theta*(kappa+theta*b)-q
            return (value,v,b) if detail else value
        if q == 0 and kappa >= 0:
            theta=0.; h=np.ones(n); b=evaluate(0.,True)[2]
        else:
            b0 = evaluate(0.,True)[2]
            rad = np.sqrt(kappa*kappa+4*max(b0,1e-15)*q)
            guess = (2*q/(rad+kappa) if kappa >= 0 and q > 0 else
                     (rad-kappa)/(2*max(b0,1e-15)))
            upper=max(guess*2,1e-12)
            # Exact sign safeguard. For theta below the Perron root, qI-K is a
            # nonsingular M-matrix, hence the bordered h is positive and r<0.
            # If h>0, Collatz-Wielandt gives sign(r)=sign(k(theta)-q).
            # Thus nonpositive h or a bordered pole is on the upper side.
            def side(t):
                try:
                    val,v,b=evaluate(t,True)
                    hh=1+t*v
                    score=(kappa+t*b) if q==0 else val
                    return (bool(np.min(hh)<=0 or score>=0),val,v,b)
                except la.LinAlgError:
                    return True,float('nan'),None,None
            for _ in range(80):
                above,val,v,b=side(upper)
                if above: break
                upper*=2
            else:
                raise RuntimeError('Stable Perron root not bracketed')
            lower=0.
            root_found=False;bisections=0
            # Fast local interpolation, followed by validation. A Schur pole
            # inside a wide interval cannot produce an accepted candidate.
            if v is not None and np.min(1+upper*v)>0:
                left=0. if q>0 else upper*1e-12
                try:
                    trial=brentq(evaluate,left,upper,xtol=1e-300,
                                 rtol=4*np.finfo(float).eps,maxiter=150)
                    vv,vv_v,vv_b=evaluate(trial,True)
                    scale=max(abs(trial*kappa),abs(trial*trial*vv_b),q,np.finfo(float).tiny)
                    root_found=(np.min(1+trial*vv_v)>0 and abs(vv)<=1e-10*scale)
                    if root_found:theta=trial;val=vv;v=vv_v;b=vv_b
                except (ValueError,RuntimeError,la.LinAlgError):
                    pass
            if not root_found:
                for bisections in range(1,151):
                    middle=lower+(upper-lower)*.5
                    above,_,_,_=side(middle)
                    if above:upper=middle
                    else:lower=middle
                    if upper-lower<=4*np.finfo(float).eps*max(abs(upper),np.finfo(float).tiny):
                        break
                candidates=[]
                for trial in [lower,upper,lower+(upper-lower)*.5]:
                    try:
                        vv,vv_v,vv_b=evaluate(trial,True)
                        if np.min(1+trial*vv_v)>0:
                            scale=max(abs(trial*kappa),abs(trial*trial*vv_b),q,np.finfo(float).tiny)
                            candidates.append((abs(vv)/scale,trial,vv,vv_v,vv_b))
                    except la.LinAlgError:
                        pass
                if not candidates:raise RuntimeError('No positive Perron candidate after guarded bisection')
                _,theta,val,v,b=min(candidates,key=lambda row:row[0])
            h=1+theta*v
            if np.min(h)<=0:
                raise RuntimeError('Chosen root is not Perron (h not positive)')
            scalar_scale=max(abs(theta*kappa),abs(theta*theta*b),q,np.finfo(float).tiny)
            if abs(val)>1e-9*scalar_scale:
                raise RuntimeError('Guarded Schur root unresolved in working precision')
        residual=infnorm((matrix_exponent(model,theta)-q*np.eye(n))@h)
        return theta,h,dict(method='stable_schur_scalar',root_strategy='positive_vector_guard',
            bisections=bisections if theta else 0,kappa=kappa,
            kappa_computed=kappa_computed,known_kappa=known_kappa,b=b,calls=calls[0],
            stable_scalar_residual=float(evaluate(theta)),
            eigen_residual=residual,seconds=time.perf_counter()-t0,
            h_dynamic_range=float(h.max()/h.min()))
    # Noncritical fallback, e.g. paper's printed substochastic Q.
    def perron(theta,vec=False):
        ev,V=la.eig(matrix_exponent(model,theta),check_finite=False)
        j=int(np.argmax(ev.real)); h=V[:,j].real
        if h.sum()<0: h=-h
        h/=h.mean()
        return (float(ev[j].real-q),h) if vec else float(ev[j].real-q)
    if q == 0 and conservative:
        p=stationary(model.Q); mean=scalar_kernel(model,0.)[3]
        drift=float(p@(model.mu-mean*model.B@np.ones(n)))
        if drift>=0: theta=0.
        else:
            upper=1.
            while perron(upper)<=0: upper*=2
            theta=brentq(perron,1e-12,upper,xtol=1e-300,rtol=4*np.finfo(float).eps)
    else:
        upper=1.
        while perron(upper)<=0: upper*=2
        theta=brentq(perron,0.,upper,xtol=1e-300,rtol=4*np.finfo(float).eps)
    _,h=perron(theta,True)
    return theta,h,dict(method='direct_eigenvalue',eigen_residual=infnorm(
        (matrix_exponent(model,theta)-q*np.eye(n))@h),seconds=time.perf_counter()-t0,
        h_dynamic_range=float(h.max()/h.min()))


def perron_pair(model, known_kappa=None, method='auto'):
    """Guarded stable Perron root with an explicitly reported spectral fallback.

    'stable' forces the positive-vector Schur safeguard, 'direct' forces a
    conventional eigenvalue root. 'auto' attempts stable and reports a direct
    fallback on numerical failure. The direct fallback does not promise small
    relative error near a double zero; its diagnostic is always retained.
    """
    if method in ('stable','direct'):
        return _perron_pair(model,known_kappa=known_kappa,method=method)
    if method!='auto':raise ValueError(method)
    tick=time.perf_counter()
    try:
        return _perron_pair(model,known_kappa=known_kappa,method='stable')
    except (ValueError,RuntimeError,la.LinAlgError,FloatingPointError) as exc:
        theta,h,info=_perron_pair(model,known_kappa=known_kappa,method='direct')
        info['stable_fallback_reason']=str(exc)
        info['seconds']=time.perf_counter()-tick
        return theta,h,info


class WeightedConstraint:
    """Orthonormal coordinates on X h*= -theta h*, U h*=h_d."""
    def __init__(self,model,theta,h):
        self.model=model; self.theta=theta; self.h=h
        self.hb=h[:model.m]; self.hd=h[model.m:]
        self.N=la.null_space(self.hb[None,:])
        self.c=np.r_[-theta*self.hb,self.hd]
        self.origin=np.outer(self.c,self.hb)/(self.hb@self.hb)

    def project(self,U,X):
        # Preserve positive off-diagonals and use diagonal for the X constraint.
        X=X.copy(); U=U.copy()
        X-=np.diag((X@self.hb+self.theta*self.hb)/self.hb)
        masses=U@self.hb
        if U.size:
            empty=masses<=0
            U[empty]=self.hd[empty,None]/self.hb.sum()
            masses=U@self.hb
            U*= (self.hd/masses)[:,None]
        return U,X

    def pack(self,U,X):
        return (np.vstack((X,U))@self.N).ravel()

    def unpack_direction(self,v):
        dY=np.asarray(v).reshape(self.model.s,self.model.m-1)@self.N.T
        return dY[self.model.m:],dY[:self.model.m]

    def reconstruct(self,z):
        Y=np.asarray(z).reshape(self.model.s,self.model.m-1)@self.N.T+self.origin
        return Y[self.model.m:],Y[:self.model.m]


def anchored_newton(model, theta=None,h=None,known_kappa=None,initial=None,
                    tol=1e-12,maxiter=60,dense=False,precondition=True,
                    allow_continuation=True):
    """Newton on the exact Perron affine manifold, analytic JVP and QR basis.

    The frozen derivative preserves the weighted zero-sum tangent space.
    With invertible full frozen derivative, extend the RHS as G N.T, apply
    its Sylvester inverse, then multiply by N: this is its exact restricted
    inverse in exact arithmetic. It preconditions the full jump Jacobian.
    Feasibility in original U,X and physical residual are verified each step.
    """
    t0=time.perf_counter(); model_s, m=model.s,model.m
    if m < 1:raise ValueError('At least one upward-capable state is required')
    if theta is None:
        theta,h,spectral=perron_pair(model,known_kappa=known_kappa)
    else:
        spectral=dict(method='supplied',eigen_residual=infnorm((matrix_exponent(model,theta)-model.q*np.eye(model.s))@h))
    coord=WeightedConstraint(model,theta,h)
    if m == 1:
        U,X=coord.reconstruct(np.empty(0))
        return U,X,dict(converged=infnorm(model.residual(U,X))<=tol,newton_steps=0,
            seconds=time.perf_counter()-t0,theta=theta,h=h.tolist(),spectral=spectral,
            history=[],seed_info=None,matvecs=0,gmres_steps=0,
            anchor_error=max(infnorm(X@coord.hb+theta*coord.hb),infnorm(U@coord.hb-coord.hd)))
    seedinfo=None
    if initial is None:
        # A regular nearby solve is only initialization. All subsequent steps
        # use the target equation and exact target spectral constraints.
        seedq=max(model.q,1e-3)
        if allow_continuation and model.q<seedq:
            seed=MAPModel(model.Q.copy(),model.Qbar.copy(),model.B.copy(),model.mu.copy(),
                model.sigma2.copy(),model.sb,model.su,seedq,model.kind,model.l,model.name+'_seed')
            U,X,seedinfo=newton_krylov(seed,tol=1e-12,maxiter=100)
            if not seedinfo['converged']: raise RuntimeError('Regular seed did not converge')
        else:
            U,X,ini=adda_lqme(model.M0,model.E,model.sb,model.su)
            M=model.M0.copy();M[:,:m]-=model.jump(U,X)
            U,X,ini=adda_lqme(M,model.E,model.sb,model.su)
    else:
        U,X=(a.copy() for a in initial)
    U,X=coord.project(U,X)
    z=coord.pack(U,X)
    U,X=coord.reconstruct(z)
    history=[]; total_jvp=0; total_gmres=0
    size=model.s*(m-1)
    for iteration in range(maxiter):
        kernel=model.kernel(X)
        R=model.residual(U,X,kernel=kernel,physical=False)
        residual=infnorm(model.H[:,None]*R)
        reduced=R@coord.N
        item=dict(iteration=iteration,residual=residual,reduced_norm=float(la.norm(reduced)))
        history.append(item)
        if residual<=tol:
            return U,X,dict(converged=True,newton_steps=iteration,seconds=time.perf_counter()-t0,
                theta=theta,h=h.tolist(),spectral=spectral,history=history,
                seed_info=seedinfo,matvecs=total_jvp,gmres_steps=total_gmres,
                anchor_error=max(infnorm(X@coord.hb+theta*coord.hb),infnorm(U@coord.hb-coord.hd)))
        calls=[0]
        def action(v):
            calls[0]+=1
            du,dx=coord.unpack_direction(v)
            return (model.jvp(U,X,du,dx,kernel)@coord.N).ravel()
        op=LinearOperator((size,size),matvec=action,dtype=float)
        rhs=-reduced.ravel()
        if dense:
            J=np.column_stack([action(v) for v in np.eye(size)])
            direction=la.solve(J,rhs,check_finite=False); status=0; krylov=[]
            item['sigma_min']=float(la.svdvals(J)[-1])
        else:
            prec=None
            if precondition:
                try:
                    inv=FrozenDerivativeInverse(model.M0,model.E,model.sb,model.su,U,X)
                    def preaction(v):
                        G=v.reshape(model.s,m-1)@coord.N.T
                        du,dx=inv.solve(G)
                        return coord.pack(du,dx)
                    # Critical no-jump cases can have singular full L0 although
                    # restricted L0 is invertible. Do not misuse a full inverse.
                    probe=preaction(rhs)
                    if not np.all(np.isfinite(probe)):
                        raise la.LinAlgError('Nonfinite full frozen inverse')
                    prec=LinearOperator((size,size),matvec=preaction,dtype=float)
                except (la.LinAlgError,ValueError,FloatingPointError) as exc:
                    item['preconditioner_fallback']=str(exc)
                    prec=None
            forcing=min(1e-4,max(3e-13,.01*residual))
            krylov=[]
            direction,status=gmres(op,rhs,M=prec,rtol=forcing,atol=0.,
                restart=min(size,100),maxiter=40,callback=lambda r:krylov.append(float(r)),
                callback_type='pr_norm')
        total_jvp+=calls[0];total_gmres+=len(krylov)
        item.update(gmres=len(krylov),jvp=calls[0],linear_status=int(status))
        step=1.; accepted=False
        for backtrack in range(45):
            zn=z+step*direction
            Un,Xn=coord.reconstruct(zn)
            off=Xn.copy();np.fill_diagonal(off,0.)
            feasible=(off.min()>=-2e-12 and Xn.sum(1).max()<=2e-12 and
                (not Un.size or (Un.min()>=-2e-12 and Un.sum(1).max()<=1+2e-12)))
            if feasible:
                Rn=model.residual(Un,Xn,physical=False)
                if la.norm(Rn@coord.N)<=(1-1e-4*step)*la.norm(reduced):
                    accepted=True;break
            step*=.5
        item['step']=step
        if not accepted:
            return U,X,dict(converged=False,reason='line_search',newton_steps=iteration,
                seconds=time.perf_counter()-t0,theta=theta,h=h.tolist(),spectral=spectral,
                history=history,seed_info=seedinfo,matvecs=total_jvp,gmres_steps=total_gmres)
        z=zn;U,X=Un,Xn
    return U,X,dict(converged=False,reason='maxiter',newton_steps=maxiter,
        seconds=time.perf_counter()-t0,theta=theta,h=h.tolist(),spectral=spectral,
        history=history,seed_info=seedinfo,matvecs=total_jvp,gmres_steps=total_gmres)


def jacobian_condition(model,U,X,theta,h):
    kernel=model.kernel(X);n=model.s*model.m
    def act(v):
        Y=v.reshape(model.s,model.m)
        return model.jvp(U,X,Y[model.m:],Y[:model.m],kernel).ravel()
    J=np.column_stack([act(v) for v in np.eye(n)])
    coord=WeightedConstraint(model,theta,h)
    nr=model.s*(model.m-1)
    def red(v):
        du,dx=coord.unpack_direction(v)
        return (model.jvp(U,X,du,dx,kernel)@coord.N).ravel()
    Jr=np.column_stack([red(v) for v in np.eye(nr)])
    sf=la.svdvals(J);sr=la.svdvals(Jr)
    return dict(full_sigma_min=float(sf[-1]),full_condition=float(sf[0]/sf[-1]),
        reduced_sigma_min=float(sr[-1]),reduced_condition=float(sr[0]/sr[-1]))
