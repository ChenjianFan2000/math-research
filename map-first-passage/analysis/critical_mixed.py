"""Conservation-constrained Newton at a genuinely mixed critical MAP.

One Brownian, one upward fluid, one downward fluid state. The conservative
generator has off-diagonal rates 1/2; drifts (2,2,-1); all states have
rate-1 exponential downward jumps of mean 1. Thus kappa=0 exactly.
"""
import json
from pathlib import Path
import numpy as np
import mpmath as mp

Q = .5 * np.ones((3, 3)) - 1.5 * np.eye(3)
MU = np.array([2., 2., -1.])
D = np.diag([.5, 0., 0.])


def expand(z):
    a, b, u = z
    return np.array([[u, 1-u]]), np.array([[-a, a], [b, -b]])


def residual(U, X):
    B = np.vstack((np.eye(2), U))
    f = np.linalg.solve(np.eye(2)-X, np.eye(2))
    return D @ B @ X @ X - MU[:, None]*(B@X) + Q@B + B@X@f


def direction(U, X, V, E):
    B = np.vstack((np.eye(2), U))
    Z = np.vstack((np.zeros((2, 2)), V))
    f = np.linalg.solve(np.eye(2)-X, np.eye(2))
    return (D @ B @ (X@E+E@X)
            - MU[:, None]*(Z@X+B@E) + Q@Z + Z@X@f + B@f@E@f)


def reduced_jacobian(U, X):
    return np.column_stack([
        direction(U, X, np.zeros((1, 2)), np.array([[-1., 1.], [0., 0.]]))[:, 0],
        direction(U, X, np.zeros((1, 2)), np.array([[0., 0.], [1., -1.]]))[:, 0],
        direction(U, X, np.array([[1., -1.]]), np.zeros((2, 2)))[:, 0],
    ])


def main():
    mp.mp.dps = 80
    def fun(a, b, u):
        r = a+b
        return (a*(r/2+2-1/(1+r))-1+u/2,
                b*(-2+1/(1+r))+(1+u)/2,
                (1+1/(1+r))*(b-u*r)+mp.mpf('.5')-u)
    exact_mp = mp.findroot(fun, (.4, .5, .5), tol=mp.mpf('1e-70'))
    exact = np.array([float(v) for v in exact_mp])
    Ustar, Xstar = expand(exact)
    columns = []
    for k in range(6):
        v = np.eye(6)[k]
        columns.append(direction(Ustar, Xstar, v[:2].reshape(1, 2),
                                 v[2:].reshape(2, 2)).ravel())
    full_J = np.column_stack(columns)
    svd_u, svd_s, svd_vh = np.linalg.svd(full_J)
    kernel = svd_vh[-1]
    V, E = kernel[:2].reshape(1, 2), kernel[2:].reshape(2, 2)
    z = np.array([.2, .8, .4])
    history = []
    for iteration in range(12):
        U, X = expand(z)
        res = residual(U, X)[:, 0]
        err = np.linalg.norm(z-exact, np.inf)
        history.append(dict(iteration=iteration, residual_inf=float(np.linalg.norm(res, np.inf)),
                            forward_error_inf=float(err)))
        if np.linalg.norm(res, np.inf) < 1e-14:
            break
        delta = np.linalg.solve(reduced_jacobian(U, X), -res)
        step = 1.
        while step > 2**-20:
            trial = z+step*delta
            Ut, Xt = expand(trial)
            if (trial[0]>0 and trial[1]>0 and 0<trial[2]<1
                    and np.linalg.norm(residual(Ut, Xt)[:, 0], np.inf)
                        < (1-1e-4*step)*np.linalg.norm(res, np.inf)):
                break
            step *= .5
        z = trial
    result = dict(
        model=dict(sb=1,su=1,sd=1,drifts=MU.tolist(),sigma_squared=[1,0,0],
                   generator=Q.tolist(),jump_rate=1,exp_rate=1,q=0,kappa=0),
        reference_parameters_80digits=[str(v) for v in exact_mp],
        reference_U=Ustar.tolist(),reference_X=Xstar.tolist(),
        reference_residual_inf=float(np.linalg.norm(residual(Ustar,Xstar),np.inf)),
        full_J_singular_values=svd_s.tolist(),
        reduced_J_singular_values=np.linalg.svd(reduced_jacobian(Ustar,Xstar),compute_uv=False).tolist(),
        full_null_direction_conservation_violation=np.r_[V.sum(1),E.sum(1)].tolist(),
        reduced_newton_history=history,
        final_parameters=z.tolist(),
    )
    Path(__file__).with_name('critical_mixed_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
