"""Exact low-rank jump-feedback reduction for mixed MAP first passage.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
The baseline source is imported without changing it. Multiple distinct jump
laws and nonnegative low-rank reset mechanisms are implemented here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time
import numpy as np
import scipy.linalg as la
from scipy.sparse.linalg import LinearOperator, gmres

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments'))
from map_solvers import ExponentialPhi, PointPhi, adda_lqme, infnorm
from ph_kernels import StarPhi, star_ph, ph_action_sylvester
from frozen_preconditioner import (FrozenDerivativeInverse, frozen_direction,
                                    normalized_frozen_residual)


class ErlangPhi:
    def __init__(self, X, rate=1., order=2):
        self.rate, self.order = rate, order
        self.R = la.solve(rate*np.eye(len(X))-X, np.eye(len(X)))
        self.T = rate*self.R
        self.powers = [np.eye(len(X))]
        for _ in range(order):
            self.powers.append(self.powers[-1]@self.T)
        self.F = self.powers[-1]

    def frechet(self, E):
        dT = self.rate*self.R@E@self.R
        return sum(self.powers[j]@dT@self.powers[self.order-1-j]
                   for j in range(self.order))


@dataclass
class JumpFamily:
    left: np.ndarray
    right: np.ndarray
    kind: str = 'exponential'
    rate: float = 1.
    order: int = 2
    size: float = 1.

    @property
    def B(self):
        return self.left@self.right

    @property
    def rank_bound(self):
        return self.left.shape[1]

    def kernel(self, X):
        if self.kind == 'exponential':
            return ExponentialPhi(X, self.rate)
        if self.kind == 'point':
            return PointPhi(X, self.size)
        if self.kind == 'erlang':
            return ErlangPhi(X, self.rate, self.order)
        if self.kind == 'star':
            return StarPhi(X, l=self.order)
        raise ValueError(self.kind)

    def ph(self):
        if self.kind == 'exponential':
            return np.ones(1), -self.rate*np.ones((1,1))
        if self.kind == 'erlang':
            T = -self.rate*np.eye(self.order)
            T += self.rate*np.diag(np.ones(self.order-1), 1)
            alpha = np.zeros(self.order); alpha[0] = 1.
            return alpha, T
        if self.kind == 'star':
            return star_ph(self.order)
        raise ValueError('This law has no exact finite PH representation')


class MultiKernelMAP:
    """Q0 gives no-jump transitions; each B_r is a reset jump intensity.

    The complete phase generator is Q0+sum B_r-diag(sum B_r*1), including
    jumps back to the same phase. C=Q0-diag(sum B_r*1)-q I.
    """
    def __init__(self, Q0, mu, sigma2, sb, su, q, families, name=''):
        self.Q0, self.mu, self.sigma2 = np.array(Q0), np.array(mu), np.array(sigma2)
        self.sb, self.su, self.q = sb, su, q
        self.s = len(mu); self.m = sb+su; self.sd = self.s-self.m
        self.families, self.name = families, name
        self.B = sum(f.B for f in families)
        self.Q = self.Q0+self.B-np.diag(self.B.sum(1))
        self.C = self.Q0-np.diag(self.B.sum(1))-q*np.eye(self.s)
        self.H = np.r_[self.sigma2[:sb]/2, self.mu[sb:self.m], -self.mu[self.m:]]
        self.E = self.mu[:sb]/self.H[:sb]
        self.M0 = -self.C/self.H[:,None]
        self.lowers = [f.left/self.H[:,None] for f in families]
        # Exact merging of repeated left factors, including distinct jump laws.
        # No numerical SVD truncation or sign-changing rank factorization is used.
        columns=[];self.family_slots=[]
        for L in self.lowers:
            slots=[]
            for col in L.T:
                found=next((j for j,x in enumerate(columns) if np.array_equal(x,col)),None)
                if found is None:
                    found=len(columns);columns.append(col.copy())
                slots.append(found)
            self.family_slots.append(slots)
        self.shared_lower=np.column_stack(columns)
        self.feedback_size = self.m*len(columns)

    def kernels(self, X):
        return [f.kernel(X) for f in self.families]

    def jump(self, U, X, kernels=None, independent=False):
        P = np.vstack((np.eye(self.m), U))
        if kernels is None:
            kernels = self.kernels(X)
        J = np.zeros((self.s,self.m))
        for fam, L, kernel in zip(self.families, self.lowers, kernels):
            if independent and fam.kind != 'point':
                alpha,T = fam.ph()
                J += L@fam.right@ph_action_sylvester(P, X, alpha,T)
            else:
                J += L@(fam.right@P@kernel.F)
        return J

    def residual(self,U,X,kernels=None,physical=False,independent=False):
        out = normalized_frozen_residual(self.M0,self.E,self.sb,self.su,U,X)
        out += self.jump(U,X,kernels,independent)
        return self.H[:,None]*out if physical else out

    def h_action(self,U,X,dU,dX,kernels):
        P = np.vstack((np.eye(self.m),U))
        Z = np.vstack((np.zeros((self.m,self.m)),dU))
        out=np.zeros((self.shared_lower.shape[1],self.m))
        for fam,ker,slots in zip(self.families,kernels,self.family_slots):
            block=fam.right@(Z@ker.F+P@ker.frechet(dX))
            for j,slot in enumerate(slots):out[slot]+=block[j]
        return out.ravel()

    def g_action(self,U,X,kernels=None):
        """The nonlinear source summary, J(U,X)=K*g(U,X)."""
        if kernels is None:kernels=self.kernels(X)
        P=np.vstack((np.eye(self.m),U))
        out=np.zeros((self.shared_lower.shape[1],self.m))
        for fam,ker,slots in zip(self.families,kernels,self.family_slots):
            block=fam.right@P@ker.F
            for j,slot in enumerate(slots):out[slot]+=block[j]
        return out.ravel()

    def k_action(self,z):
        return self.shared_lower@z.reshape(self.shared_lower.shape[1],self.m)

    def jvp(self,U,X,dU,dX,kernels):
        return (frozen_direction(self.M0,self.E,self.sb,self.su,U,X,dU,dX)
                + self.k_action(self.h_action(U,X,dU,dX,kernels)))

    def pack(self,U,X):
        return np.vstack((X,U)).ravel()

    def unpack(self,y):
        A = np.asarray(y).reshape(self.s,self.m)
        return A[self.m:],A[:self.m]

    def structure(self,U,X):
        off = X.copy(); np.fill_diagonal(off,0.)
        return {'min_u':float(U.min()) if U.size else 0.,
                'min_offdiag':float(off.min()),'max_x_rowsum':float(X.sum(1).max()),
                'max_u_rowsum':float(U.sum(1).max()) if U.size else 0.}


class ReducedDerivative:
    """J=L0+K H, A=-L0^{-1}K, C=H A.

    Solve J delta=-F using delta=b+A(I-C)^{-1}H b,
    b=-L0^{-1}F. No full (s*m)^2 Jacobian is formed.
    """
    def __init__(self,model,U,X,kernels=None):
        self.model,self.U,self.X = model,U,X
        self.kernels = model.kernels(X) if kernels is None else kernels
        self.frozen = FrozenDerivativeInverse(model.M0,model.E,model.sb,model.su,U,X)
        columns=[]
        for z in np.eye(model.feedback_size):
            dU,dX=self.frozen.solve(-model.k_action(z))
            columns.append(model.pack(dU,dX))
        self.A=np.column_stack(columns)
        self.C=np.column_stack([self.h(a) for a in self.A.T])
        self.lu=la.lu_factor(np.eye(model.feedback_size)-self.C)

    def h(self,vector):
        dU,dX=self.model.unpack(vector)
        return self.model.h_action(self.U,self.X,dU,dX,self.kernels)

    def direction(self,residual):
        dU,dX=self.frozen.solve(-residual)
        b=self.model.pack(dU,dX)
        return b+self.A@la.lu_solve(self.lu,self.h(b))

    def diagnostics(self):
        return {'min_A':float(self.A.min()),'min_core':float(self.C.min()),
                'rho_core':float(np.max(np.abs(la.eigvals(self.C)))),
                'cond_core':float(np.linalg.cond(np.eye(len(self.C))-self.C))}


def solve(model, method='reduced', tol=1e-12, maxiter=60, full_steps=True):
    start=time.perf_counter()
    U,X,info=adda_lqme(model.M0,model.E,model.sb,model.su)
    hist=[]; n=model.s*model.m
    for k in range(maxiter):
        ker=model.kernels(X)
        F=model.residual(U,X,ker)
        residual=infnorm(model.H[:,None]*F)
        rec={'step':k,'residual':residual,'min_residual':float(F.min())}
        hist.append(rec)
        if residual<=tol:
            return U,X,{'converged':True,'steps':k,'history':hist,'seconds':time.perf_counter()-start}
        if method=='reduced':
            reduced=ReducedDerivative(model,U,X,ker)
            delta=reduced.direction(F); rec.update(reduced.diagnostics())
        elif method=='dense':
            J=np.column_stack([model.jvp(U,X,*model.unpack(v),ker).ravel() for v in np.eye(n)])
            delta=la.solve(J,-F.ravel())
        elif method=='gmres':
            frozen=FrozenDerivativeInverse(model.M0,model.E,model.sb,model.su,U,X)
            action=lambda v:model.jvp(U,X,*model.unpack(v),ker).ravel()
            prec=lambda v:model.pack(*frozen.solve(v.reshape(model.s,model.m)))
            count=[0]
            def cb(_):count[0]+=1
            delta,status=gmres(LinearOperator((n,n),matvec=action),-F.ravel(),
                               M=LinearOperator((n,n),matvec=prec),rtol=1e-11,
                               atol=0.,restart=min(n,100),maxiter=5,callback=cb,
                               callback_type='pr_norm')
            rec['gmres_iterations']=count[0];rec['gmres_status']=status
        else: raise ValueError(method)
        dU,dX=model.unpack(delta)
        rec['min_direction']=float(delta.min())
        rec['linear_error']=float(la.norm(model.jvp(U,X,dU,dX,ker)+F,np.inf))
        factor=1.
        if not full_steps:
            for _ in range(32):
                newU,newX=U+factor*dU,X+factor*dX
                st=model.structure(newU,newX)
                if (st['min_u']>=-1e-12 and st['min_offdiag']>=-1e-12 and
                    st['max_x_rowsum']<=1e-12 and st['max_u_rowsum']<=1+1e-12 and
                    la.norm(model.residual(newU,newX)) <= (1-1e-4*factor)*la.norm(F)):
                    break
                factor*=.5
            else: raise ArithmeticError('line search failed')
        rec['factor']=factor
        U,X=U+factor*dU,X+factor*dX
    return U,X,{'converged':False,'steps':maxiter,'history':hist,'seconds':time.perf_counter()-start}


def random_model(seed,s=9,ranks=(1,1),kinds=('exponential','erlang'),q=.03):
    rng=np.random.default_rng(seed); sb=s//3;su=s//3;sd=s-sb-su
    rates=rng.uniform(.02,.3,(s,s));np.fill_diagonal(rates,0.)
    Q0=rates-np.diag(rates.sum(1))
    mu=np.r_[rng.uniform(-1.,2.,sb),rng.uniform(.3,2.,su),-rng.uniform(.3,2.,sd)]
    sig=np.r_[rng.uniform(.3,2.,sb),np.zeros(s-sb)]
    fams=[]
    for rank,kind in zip(ranks,kinds):
        L=rng.uniform(.01,.3,(s,rank))
        R=rng.uniform(.1,1.,(rank,s));R/=R.sum(1,keepdims=True)
        fams.append(JumpFamily(L,R,kind,rate=rng.uniform(.5,2.),order=3,size=.7))
    return MultiKernelMAP(Q0,mu,sig,sb,su,q,fams,f'seed{seed}_s{s}')


def source_newton(model,tol=1e-12,maxiter=60):
    """Newton in d source variables with exact frozen-problem ADDA recovery.

    This solves w=g(Psi(w)), where A0(Psi(w))+K*w=0. It is an exact
    nonlinear dimension reduction; its iterates need not equal full Newton's.
    """
    start=time.perf_counter();w=np.zeros(model.feedback_size);hist=[]
    for iteration in range(maxiter):
        M=model.M0.copy();M[:,:model.m]-=model.k_action(w)
        U,X,inner=adda_lqme(M,model.E,model.sb,model.su)
        kernels=model.kernels(X);res=model.residual(U,X,kernels)
        norm=infnorm(model.H[:,None]*res)
        z=model.g_action(U,X,kernels)-w
        record={'iteration':iteration,'residual':norm,'min_source_residual':float(z.min()),
                'source_residual_inf':float(np.max(np.abs(z))),'adda_steps':inner['steps']}
        hist.append(record)
        if norm<=tol:
            return U,X,{'converged':True,'steps':iteration,'history':hist,'seconds':time.perf_counter()-start}
        red=ReducedDerivative(model,U,X,kernels)
        delta=la.lu_solve(red.lu,z)
        record.update(red.diagnostics());record['min_source_increment']=float(delta.min())
        w+=delta
    return U,X,{'converged':False,'steps':maxiter,'history':hist,'seconds':time.perf_counter()-start}
