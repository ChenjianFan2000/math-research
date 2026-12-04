"""Reproducible MAP first-passage solvers and structured Newton improvement.

Paper: Liu, Xue, Zhang, J. Sci. Comput. 103:81 (2025).
Algorithms 1 and 2 are reconstructed from the supplied paper, not author code.
All arrays use float64. Physical residuals use the paper's equation (1.4).
"""
from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
import scipy.linalg as la
from scipy.sparse.linalg import LinearOperator, gmres

from ph_kernels import (StarPhi, star_ph, ph_action_sylvester,
                        ph_action_reused_schur)
from frozen_preconditioner import (FrozenDerivativeInverse, frozen_direction,
                                    normalized_frozen_residual)


def infnorm(A):
    return float(la.norm(A, np.inf)) if A.size else 0.0


class ExponentialPhi:
    def __init__(self, X, rate=1.0):
        self.rate = rate
        self.R = la.solve(rate*np.eye(len(X))-X, np.eye(len(X)), check_finite=False)
        self.F = rate*self.R

    def frechet(self, E):
        return self.rate*self.R@E@self.R


class PointPhi:
    def __init__(self, X, size=1.0):
        self.X = X.copy()
        self.size = size
        self.F = la.expm(size*X)

    def frechet(self, E):
        return la.expm_frechet(self.size*self.X, self.size*E, compute_expm=False)


@dataclass
class MAPModel:
    Q: np.ndarray
    Qbar: np.ndarray
    B: np.ndarray
    mu: np.ndarray
    sigma2: np.ndarray
    sb: int
    su: int
    q: float
    kind: str = 'star'
    l: int = 10
    name: str = ''

    def __post_init__(self):
        self.s = len(self.Q)
        self.m = self.sb+self.su
        self.sd = self.s-self.m
        # B includes all jumps, both on state transitions and compound Poisson.
        lam = np.diag(self.B)
        self.C = self.Qbar - np.diag(lam) - self.q*np.eye(self.s)
        self.H = np.r_[self.sigma2[:self.sb]/2,
                       self.mu[self.sb:self.m], -self.mu[self.m:]]
        if np.any(self.H <= 0):
            raise ValueError('States must be ordered b,u,d with nonzero speed.')
        self.E = self.mu[:self.sb]/self.H[:self.sb]
        self.M0 = -self.C/self.H[:, None]
        self.Bn = self.B/self.H[:, None]
        if self.kind == 'star':
            self.alpha, self.T = star_ph(self.l)
        elif self.kind == 'exponential':
            self.alpha, self.T = np.ones(1), -np.ones((1, 1))

    def kernel(self, X):
        if self.kind == 'star':
            return StarPhi(X, l=self.l)
        if self.kind == 'exponential':
            return ExponentialPhi(X)
        if self.kind == 'point':
            return PointPhi(X)
        raise ValueError(self.kind)

    def jump(self, U, X, method='shared', kernel=None):
        V = np.vstack((np.eye(self.m), U))
        if method == 'syl':
            return self.Bn@ph_action_sylvester(V, X, self.alpha, self.T)
        if method == 'schur':
            return self.Bn@ph_action_reused_schur(V, X, self.alpha, self.T)
        kernel = self.kernel(X) if kernel is None else kernel
        return self.Bn@V@kernel.F

    def residual(self, U, X, kernel=None, method='shared', physical=True):
        R = normalized_frozen_residual(self.M0, self.E, self.sb, self.su, U, X)
        R += self.jump(U, X, method, kernel)
        return self.H[:, None]*R if physical else R

    def jvp(self, U, X, dU, dX, kernel):
        R = frozen_direction(self.M0, self.E, self.sb, self.su, U, X, dU, dX)
        V = np.vstack((np.eye(self.m), U))
        dV = np.vstack((np.zeros((self.m, self.m)), dU))
        return R+self.Bn@(dV@kernel.F+V@kernel.frechet(dX))

    def structure(self, U, X):
        off = X.copy()
        np.fill_diagonal(off, 0.)
        return dict(min_u=float(U.min()) if U.size else 0.,
                    min_offdiag=float(off.min()),
                    max_x_rowsum=float(X.sum(1).max()),
                    max_u_rowsum=float(U.sum(1).max()) if U.size else 0.,
                    spectral_abscissa=float(la.eigvals(X).real.max()))


def make_model(example=3, s=15, q=None, lam=.1, l=10, conservative=False,
               kind=None):
    if s % 3:
        raise ValueError('s must be divisible by 3')
    h = s//3
    Q = np.diag(-2*np.ones(s))+np.diag(np.ones(s-1), 1)+np.diag(np.ones(s-1), -1)
    if conservative:
        Q[0, 0] = Q[-1, -1] = -1
    if example == 2:
        Q = -np.eye(s)+np.diag(np.ones(s-1), 1)
        Q[-1, 0] = 1.
    if example in (1, 2):
        B = np.diag(np.full(s-1, .9 if example == 1 else 1.), 1)
        Qbar = Q-B
        kind = 'exponential'
        q = 0. if q is None else q
    else:
        B = lam*np.eye(s)
        Qbar = Q.copy()
        q = .01 if q is None else q
        kind = kind or 'star'
    return MAPModel(Q, Qbar, B, np.r_[np.ones(2*h), -np.ones(h)],
                    np.r_[np.ones(h), np.zeros(2*h)], h, h, q, kind, l,
                    f'ex{example}_s{s}_{"conservative" if conservative else "printed"}_{kind}')


def adda_lqme(M, Edrift, sb, su, tol=4e-15, maxiter=100, safe_shift=True):
    """Paper Algorithm 1, using solves rather than explicit inverse matrices.

    eta1=1.1 and eta2=.9. A scale-aware positive floor repairs delta=0.
    With strictly positive delta (all timed paper cases) this gives the same
    shift as the stated algorithm, apart from a stable quadratic-root formula.
    """
    s = len(M)
    m, sd, n = sb+su, s-sb-su, s-su
    diag = np.diag(M)[:sb]
    e = np.asarray(Edrift)
    rad = np.hypot(e, 2*np.sqrt(np.maximum(diag, 0)))
    delta = np.empty(sb)
    pos = e >= 0
    np.divide(2*diag, rad+e, out=delta, where=pos & ((rad+e) > 0))
    delta[pos & ((rad+e) == 0)] = 0
    delta[~pos] = (rad[~pos]-e[~pos])/2
    shift = 1.1*delta
    if safe_shift:
        # Applied only where multiplication has not produced a strict shift.
        mask = shift <= delta
        shift[mask] = delta[mask]+.1*np.maximum(1., rad[mask])
    A = np.zeros((n, n)); BB = np.zeros((m, m))
    C = np.zeros((n, m)); D = np.zeros((m, n))
    A[:sb, :sb] = np.diag(e+shift)
    A[:sb, sb:] = M[:sb, m:]
    A[sb:, sb:] = M[m:, m:]
    BB[:sb, :sb] = np.diag(shift)
    BB[sb:, :] = M[sb:m, :m]
    C[:sb, :] = -M[:sb, :m]
    C[np.arange(sb), np.arange(sb)] += shift*(shift+e)
    C[sb:, :] = -M[m:, :m]
    D[:sb, :sb] = np.eye(sb)
    D[sb:, sb:] = -M[sb:m, m:]
    aa, bb = .9/np.diag(A).max(), .9/np.diag(BB).max()
    Im, In = np.eye(m), np.eye(n)
    init_left = np.block([[aa*BB+Im, -bb*D], [-aa*C, bb*A+In]])
    init_right = np.block([[Im-bb*BB, aa*D], [bb*C, In-aa*A]])
    S = la.solve(init_left, init_right, check_finite=False)
    Ek, Yk, Zk, Fk = S[:m, :m], S[:m, m:], S[m:, :m], S[m:, m:]
    history = []
    for k in range(maxiter):
        l1 = la.lu_factor(Im-Yk@Zk, check_finite=False)
        l2 = la.lu_factor(In-Zk@Yk, check_finite=False)
        En = Ek@la.lu_solve(l1, Ek, check_finite=False)
        Fn = Fk@la.lu_solve(l2, Fk, check_finite=False)
        Zn = Zk+Fk@la.lu_solve(l2, Zk@Ek, check_finite=False)
        Yn = Yk+Ek@la.lu_solve(l1, Yk@Fk, check_finite=False)
        change = infnorm(Zn-Zk)
        history.append(change)
        Ek, Fk, Zk, Yk = En, Fn, Zn, Yn
        if change <= tol*(1+infnorm(Zk)):
            break
    else:
        raise RuntimeError('ADDA failed to converge')
    U, X = Zk[sb:], -(BB-D@Zk)
    return U, X, dict(steps=k+1, history=history, dimension=m+n)


def fixed_point(model, method='shared', tol=1e-12, maxiter=20000,
                stop='residual'):
    start = time.perf_counter()
    U, X, info = adda_lqme(model.M0, model.E, model.sb, model.su)
    inner = info['steps']
    hist = []
    for k in range(maxiter):
        J = model.jump(U, X, method=method)
        R = model.H[:, None]*(normalized_frozen_residual(
            model.M0, model.E, model.sb, model.su, U, X)+J)
        res = infnorm(R)
        hist.append(dict(iteration=k, residual=res, seconds=time.perf_counter()-start))
        if stop == 'residual' and res <= tol:
            return U, X, dict(converged=True, outer_steps=k+1, inner_steps=inner,
                             history=hist, seconds=time.perf_counter()-start)
        M = model.M0.copy()
        M[:, :model.m] -= J
        Un, Xn, infon = adda_lqme(M, model.E, model.sb, model.su)
        inner += infon['steps']
        change = max(infnorm(Un-U), infnorm(Xn-X))
        hist[-1]['change'] = change
        U, X = Un, Xn
        if stop == 'step' and change <= tol:
            return U, X, dict(converged=True, outer_steps=k+2, inner_steps=inner,
                             history=hist, seconds=time.perf_counter()-start)
    return U, X, dict(converged=False, outer_steps=maxiter, inner_steps=inner,
                     history=hist, seconds=time.perf_counter()-start)


def fluid_embedding(model, tol=4e-15):
    if model.kind not in ('star', 'exponential'):
        raise ValueError('No finite exact PH embedding for this jump kernel')
    start = time.perf_counter()
    s, m = model.s, model.m
    alpha, T = model.alpha, model.T
    l = len(alpha)
    t = -T@np.ones(l)
    edges = np.argwhere(model.B > 0)
    N = s+l*len(edges)
    Qext = np.zeros((N, N))
    Qext[:s, :s] = model.C
    for k, (i, j) in enumerate(edges):
        ids = slice(s+k*l, s+(k+1)*l)
        Qext[i, ids] = model.B[i, j]*alpha
        Qext[ids, j] = t
        Qext[ids, ids] = T
    Hext = np.r_[model.H, np.ones(N-s)]
    M = -Qext/Hext[:, None]
    Uext, X, info = adda_lqme(M, model.E, model.sb, model.su, tol=tol)
    U = Uext[:model.sd]
    info.update(seconds=time.perf_counter()-start, converged=True, states=N)
    return U, X, info


def newton_krylov(model, tol=1e-12, maxiter=60, warm=2, precondition=True,
                  constrained=False, dense=False, initial=None):
    """Exact-JVP Newton with cached Sylvester preconditioner and line search.

    Warm start: original monotone algorithm. Backtracking enforces numerical
    probability feasibility and Armijo residual decrease. This is a practical
    safeguard, not a proof of global convergence. Full-step nonsingular local
    iterations have the standard Newton convergence guarantee.

    constrained=True uses U1=1, X1=0, only valid for q=0, a conservative Q,
    and nonnegative asymptotic drift. Dense Jacobian is for small verification.
    """
    start = time.perf_counter()
    warm_inner = 0
    if initial is None:
        U, X, ini = adda_lqme(model.M0, model.E, model.sb, model.su)
        warm_inner = ini['steps']
        for _ in range(max(0, warm-1)):
            M = model.M0.copy()
            M[:, :model.m] -= model.jump(U, X)
            U, X, warm_info = adda_lqme(M, model.E, model.sb, model.su)
            warm_inner += warm_info['steps']
    else:
        U, X = (np.array(v, dtype=float, copy=True) for v in initial)
        if U.shape != (model.sd, model.m) or X.shape != (model.m, model.m):
            raise ValueError('Initial U,X have incompatible shapes')
        warm = 0
    if constrained:
        if model.q != 0 or np.max(np.abs(model.Q.sum(1))) > 1e-12:
            raise ValueError('Conservation constraints require no killing')
        stat = model.Q.T.copy()
        stat[-1] = 1.
        target = np.zeros(model.s); target[-1] = 1.
        pi = la.solve(stat, target, check_finite=False)
        # Every currently implemented common jump law has mean one.
        kappa = float(pi@(model.mu-model.B@np.ones(model.s)))
        if kappa < -1e-12:
            raise ValueError('Conservation constraints require nonnegative drift')
        # Preserve positive off-diagonal entries while imposing known row sums.
        X = X-np.diag(X.sum(1))
        rowmass = U.sum(1)
        if np.any(rowmass == 0):
            U[rowmass == 0] = 1./model.m
            rowmass = U.sum(1)
        U = U/rowmass[:, None]
    m, s = model.m, model.s
    width = m-1 if constrained else m
    size = s*width
    hist = []
    total_matvec = 0
    fallback = 0

    def pack(dU, dX):
        return np.vstack((dX, dU))[:, :width].ravel()

    def unpack(v):
        Z = np.asarray(v).reshape(s, width)
        if constrained:
            Z = np.column_stack((Z, -Z.sum(1)))
        return Z[m:], Z[:m]

    for iteration in range(maxiter):
        kernel = model.kernel(X)
        R = model.residual(U, X, kernel=kernel, physical=False)
        residual = infnorm(model.H[:, None]*R)
        item = dict(iteration=iteration, residual=residual,
                    seconds=time.perf_counter()-start)
        hist.append(item)
        if residual <= tol:
            return U, X, dict(converged=True, newton_steps=iteration,
                             matvecs=total_matvec, fallback=fallback,
                             warm_steps=warm, warm_adda_steps=warm_inner, history=hist,
                             seconds=time.perf_counter()-start)
        count = [0]
        def action(v):
            count[0] += 1
            du, dx = unpack(v)
            return model.jvp(U, X, du, dx, kernel)[:, :width].ravel()
        op = LinearOperator((size, size), matvec=action, dtype=float)
        rhs = -R[:, :width].ravel()
        if dense:
            J = np.column_stack([action(v) for v in np.eye(size)])
            direction = la.solve(J, rhs, check_finite=False)
            status = 0
            gmres_count = 0
        else:
            prec = None
            if precondition:
                inv = FrozenDerivativeInverse(model.M0, model.E, model.sb,
                                              model.su, U, X)
                def preaction(v):
                    G = v.reshape(s, width)
                    if constrained:
                        # The frozen derivative maps the row-sum-zero tangent
                        # space onto itself. Its restricted inverse is obtained
                        # by extending the RHS with minus its row sums.
                        G = np.column_stack((G, -G.sum(1)))
                    du, dx = inv.solve(G)
                    return pack(du, dx)
                prec = LinearOperator((size, size), matvec=preaction, dtype=float)
            krylov = []
            forcing = min(.01, max(1e-11, .05*residual))
            direction, status = gmres(op, rhs, M=prec, rtol=forcing,
                                      atol=0., restart=min(size, 80), maxiter=40,
                                      callback=lambda r: krylov.append(float(r)),
                                      callback_type='pr_norm')
            gmres_count = len(krylov)
        total_matvec += count[0]
        du, dx = unpack(direction)
        item.update(gmres=gmres_count, jvp=count[0], linear_status=int(status),
                    direction_norm=max(infnorm(du), infnorm(dx)))
        # This loose tolerance only admits rounding-level violations.
        feasibility_tol = 2e-12
        oldnorm = la.norm(R)
        step = 1.
        accepted = False
        for bt in range(32):
            Un, Xn = U+step*du, X+step*dx
            off = Xn.copy(); np.fill_diagonal(off, 0.)
            feasible = (off.min() >= -feasibility_tol and
                        (Un.min() >= -feasibility_tol if Un.size else True) and
                        Xn.sum(1).max() <= feasibility_tol and
                        (Un.sum(1).max() <= 1+feasibility_tol if Un.size else True))
            if feasible:
                Rn = model.residual(Un, Xn, physical=False)
                if la.norm(Rn) <= (1-1e-4*step)*oldnorm:
                    accepted = True
                    break
            step *= .5
        if not accepted:
            if constrained:
                raise RuntimeError('Constrained Newton line search stalled')
            M = model.M0.copy(); M[:, :m] -= model.jump(U, X, kernel=kernel)
            Un, Xn, _ = adda_lqme(M, model.E, model.sb, model.su)
            fallback += 1
            item['fallback'] = True
            step = 0.
        item['step'] = step
        U, X = Un, Xn
    return U, X, dict(converged=False, newton_steps=maxiter, matvecs=total_matvec,
                     fallback=fallback, warm_steps=warm, warm_adda_steps=warm_inner, history=hist,
                     seconds=time.perf_counter()-start)


if __name__ == '__main__':
    import json
    model = make_model(s=15)
    for name, run in [('fixed_shared', lambda: fixed_point(model)),
                      ('fixed_syl', lambda: fixed_point(model, 'syl')),
                      ('fluid', lambda: fluid_embedding(model)),
                      ('newton', lambda: newton_krylov(model))]:
        U, X, info = run()
        short = {k:v for k,v in info.items() if k != 'history'}
        short['residual'] = infnorm(model.residual(U, X, method='syl'))
        short['structure'] = model.structure(U, X)
        print(name, json.dumps(short), flush=True)
        if name == 'newton':
            print(json.dumps(info['history'], indent=2))
