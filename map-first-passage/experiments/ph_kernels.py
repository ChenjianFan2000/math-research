"""Exact shared phase-type jump kernels for Liu--Xue--Zhang (2025), Example 3.

No approximation of the jump law is made.  ``StarPhi`` eliminates the star PH
states analytically.  ``ph_matrix`` and ``ph_action_sylvester`` are deliberately
independent Sylvester-equation reference implementations.

Run the independently checked identities with:
    OPENBLAS_NUM_THREADS=1 python experiments/ph_kernels.py --validate

Requires NumPy and SciPy.  All computations use float64.
"""

from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache

import numpy as np
import scipy.linalg as la


def _star_parameters(l=10, r1=2.0, r2=1.0, c=1.5):
    if not isinstance(l, (int, np.integer)) or l < 1:
        raise ValueError("l must be a positive integer")
    if not (r1 > 1 and 0 < r2 < r1 and c > 0):
        raise ValueError("Require r1 > 1, 0 < r2 < r1, and c > 0")
    powers = np.arange(1, l, dtype=float)
    a = (1.0 / float(r1)) ** powers
    b = (float(r2) / float(r1)) ** powers
    # Exact expected absorption time before normalising the PH mean to one.
    scale = (1.0 + np.sum(a / b)) / float(c)
    return a, b, scale


def star_ph(l=10, r1=2.0, r2=1.0, c=1.5):
    """Return (alpha, T) for the mean-one star PH law in paper Example 3."""
    a, b, scale = _star_parameters(l, r1, r2, c)
    T = np.zeros((l, l))
    T[0, 0] = -(c + np.sum(a))
    T[0, 1:] = a
    T[1:, 0] = b
    T[np.arange(1, l), np.arange(1, l)] = -b
    T *= scale
    alpha = np.zeros(l)
    alpha[0] = 1.0
    return alpha, T


def ph_action_sylvester(B, X, alpha, T):
    """Compute B f(X) via the individual PH Sylvester equations (paper 6.3).

    One Sylvester equation is solved for each row of B.  This intentionally
    reproduces the unbatched kernel used as a transparent reference baseline.
    SciPy's solve_sylvester uses Schur decompositions; there is no quadrature.
    """
    X = np.asarray(X, dtype=float)
    B = np.atleast_2d(np.asarray(B, dtype=float))
    alpha = np.asarray(alpha, dtype=float).reshape(-1)
    T = np.asarray(T, dtype=float)
    m = X.shape[0]
    if X.shape != (m, m) or B.shape[1] != m:
        raise ValueError("Incompatible B and X dimensions")
    if T.shape != (len(alpha), len(alpha)):
        raise ValueError("Incompatible alpha and T dimensions")
    t = -T @ np.ones(T.shape[0])
    result = np.empty_like(B)
    for i, row in enumerate(B):
        W = la.solve_sylvester(T, X, -t[:, None] * row[None, :])
        result[i] = alpha @ W
    return result


def ph_matrix(X, alpha, T):
    """Generic, independent Sylvester reference for f(X)=E[exp(J X)]."""
    return ph_action_sylvester(np.eye(np.asarray(X).shape[0]), X, alpha, T)


def ph_action_reused_schur(B, X, alpha, T):
    """Stronger Sylvester baseline: share both Schur factors over all rows.

    This avoids conflating the exact rational-kernel improvement with simply
    recomputing an identical Schur decomposition for each state.  The generic
    PH state dimension is retained in the triangular Sylvester solves.
    """
    B = np.atleast_2d(np.asarray(B, dtype=float))
    X = np.asarray(X, dtype=float)
    T = np.asarray(T, dtype=float)
    alpha = np.asarray(alpha, dtype=float).reshape(-1)
    R, U = la.schur(T, output="real", check_finite=False)
    S, V = la.schur(X.T, output="real", check_finite=False)
    tbar = U.T @ (-T @ np.ones(T.shape[0]))
    abar = alpha @ U
    Bbar = B @ V
    result = np.empty_like(B)
    trsyl = la.get_lapack_funcs("trsyl", (R, S, B))
    for i, row in enumerate(Bbar):
        rhs = -tbar[:, None] * row[None, :]
        Y, scale, info = trsyl(R, S, rhs, tranb="T")
        if info != 0:
            raise la.LinAlgError(f"TRSYL returned info={info}")
        # LAPACK solves R*Y+Y*S.T=scale*rhs; undo any overflow scaling.
        result[i] = (abar @ Y) / scale
    return result @ V.T


class StarPhi:
    """Cache exact shared-PH f(X), resolvents, and its Frechet derivative.

    Parameters p_i=h*a_i, q_i=h*b_i and d=h*c obey
        R_i=(q_i I-X)^(-1), P=I+sum_i p_i R_i,
        A=d I-X P, f(X)=d A^(-1).

    A uses the cancellation-avoiding expression above.  The derivative instead
    uses a sum with positive coefficients:
        L_f(X,E) = f(X) [E+sum_i p_i*q_i R_i E R_i] f(X)/d.

    For a subgenerator X all inverses exist, and R_i, f(X) are nonnegative in
    exact arithmetic.  The implementation uses linear solves, not np.inv.
    Full resolvents are retained because a dense Frechet application needs
    both their left and right actions.  Storage is O(l*m**2).
    """

    def __init__(self, X, l=10, r1=2.0, r2=1.0, c=1.5):
        self.X = np.asarray(X, dtype=float).copy()
        m = self.X.shape[0]
        if self.X.shape != (m, m):
            raise ValueError("X must be square")
        a, b, scale = _star_parameters(l, r1, r2, c)
        self.p = scale * a
        self.q = scale * b
        self.d = scale * float(c)
        eye = np.eye(m)
        self.resolvents = []
        P = eye.copy()
        for pi, qi in zip(self.p, self.q):
            R = la.solve(qi * eye - self.X, eye, check_finite=False)
            self.resolvents.append(R)
            P += pi * R
        self.A = self.d * eye - self.X @ P
        self.F = la.solve(self.A, self.d * eye, check_finite=False)

    def frechet(self, direction):
        """Apply the exact Frechet derivative at cached X to a matrix E."""
        E = np.asarray(direction, dtype=float)
        if E.shape != self.X.shape:
            raise ValueError("direction must have the same shape as X")
        S = E.copy()
        for pi, qi, R in zip(self.p, self.q, self.resolvents):
            S += (pi * qi) * (R @ E @ R)
        return (self.F @ S @ self.F) / self.d


@lru_cache(maxsize=32)
def _star_hyperexponential_cached(l, r1, r2, c):
    a, b, scale = _star_parameters(l, r1, r2, c)
    S = np.zeros((l, l))
    S[0, 0] = -scale * (c + np.sum(a))
    S[0, 1:] = S[1:, 0] = scale * np.sqrt(a*b)
    S[np.arange(1, l), np.arange(1, l)] = -scale * b
    eigenvalues, vectors = la.eigh(S, check_finite=False)
    rates = -eigenvalues
    if np.any(rates <= 0):
        raise ArithmeticError("A PH rate was unresolved; use StarPhi instead")
    weights = (scale*c) * vectors[0, :]**2 / rates
    # No ad hoc normalisation: preserve the numerical spectral representation.
    return tuple(rates), tuple(weights)


def star_hyperexponential(l=10, r1=2.0, r2=1.0, c=1.5):
    """Return rates and weights of the star PH's exact exponential mixture.

    The spectral construction is accurate for the paper's l=10 parameters.
    For extremely separated rates, the smallest eigenvalue can lose relative
    accuracy; StarPhi avoids that eigenvalue computation.
    """
    rates, weights = _star_hyperexponential_cached(l, r1, r2, c)
    return np.array(rates), np.array(weights)


class HyperexponentialPhi:
    """Alternative positive-sum implementation for this particular PH law.

    f(X)=sum_k w_k*theta_k*(theta_k I-X)^(-1), and
    L_f(X,E)=sum_k w_k*theta_k*R_k E R_k.

    This uses l resolvents, while StarPhi uses l-1 resolvents and one final
    solve. The summation representation avoids the final matrix inverse and
    permits direct reuse for shared hyperexponential jump laws.
    """

    def __init__(self, X, l=10, r1=2.0, r2=1.0, c=1.5):
        self.X = np.asarray(X, dtype=float).copy()
        m = self.X.shape[0]
        if self.X.shape != (m, m):
            raise ValueError("X must be square")
        self.rates, self.weights = star_hyperexponential(l, r1, r2, c)
        self.coefficients = self.rates * self.weights
        self.resolvents = []
        self.F = np.zeros_like(self.X)
        eye = np.eye(m)
        for rate, coefficient in zip(self.rates, self.coefficients):
            R = la.solve(rate*eye-self.X, eye, check_finite=False)
            self.resolvents.append(R)
            self.F += coefficient * R

    def frechet(self, direction):
        E = np.asarray(direction, dtype=float)
        if E.shape != self.X.shape:
            raise ValueError("direction must have the same shape as X")
        result = np.zeros_like(E)
        for coefficient, R in zip(self.coefficients, self.resolvents):
            result += coefficient * (R @ E @ R)
        return result


def star_phi(X, l=10, r1=2.0, r2=1.0, c=1.5, direction=None):
    """Compute f(X), optionally returning (f(X), L_f(X,direction))."""
    kernel = StarPhi(X, l, r1, r2, c)
    if direction is None:
        return kernel.F
    return kernel.F, kernel.frechet(direction)


def validate():
    """Independent value, derivative, conservation and quadrature checks."""
    from scipy.integrate import quad_vec

    rng = np.random.default_rng(20261204)
    out = {"seed": 20261204, "cases": []}
    alpha, T = star_ph()
    out["ph_mean"] = float(-alpha @ la.solve(T, np.ones(len(alpha))))
    for label, kill in [("killed", 0.13), ("conservative", 0.0)]:
        m = 5
        off = rng.uniform(0.0, 0.3, (m, m))
        np.fill_diagonal(off, 0.0)
        X = off - np.diag(off.sum(axis=1) + kill)
        E = rng.normal(size=(m, m))
        E /= la.norm(E, 2)
        cache = StarPhi(X)
        hyper = HyperexponentialPhi(X)
        ref = ph_matrix(X, alpha, T)
        B = rng.uniform(size=(7, m))
        action_ref = ph_action_sylvester(B, X, alpha, T)
        action_schur = ph_action_reused_schur(B, X, alpha, T)
        step = 1e-5
        fd = (star_phi(X + step * E) - star_phi(X - step * E)) / (2 * step)
        L = cache.frechet(E)
        block = np.block([[X, E], [np.zeros_like(X), X]])
        block_ref = ph_matrix(block, alpha, T)[:m, m:]
        positive_direction = rng.uniform(size=(m, m))
        case = {
            "label": label,
            "sylvester_abs_inf": float(la.norm(cache.F-ref, np.inf)),
            "hyperexponential_abs_inf": float(la.norm(hyper.F-ref, np.inf)),
            "hyperexponential_frechet_rel_inf": float(la.norm(hyper.frechet(E)-L, np.inf)/la.norm(L, np.inf)),
            "action_abs_inf": float(la.norm(B @ cache.F-action_ref, np.inf)),
            "reused_schur_abs_inf": float(la.norm(action_schur-action_ref, np.inf)),
            "frechet_central_difference_rel_inf": float(la.norm(L-fd, np.inf)/la.norm(L, np.inf)),
            "frechet_block_sylvester_rel_inf": float(la.norm(L-block_ref, np.inf)/la.norm(L, np.inf)),
            "min_entry": float(cache.F.min()),
            "max_row_sum": float(cache.F.sum(axis=1).max()),
            "positive_derivative_min": float(cache.frechet(positive_direction).min()),
        }
        if kill > 0:
            t = -T @ np.ones(len(alpha))
            def integrand(y):
                density = float(alpha @ la.expm(y*T) @ t)
                return density * la.expm(y*X)
            start = time.perf_counter()
            quad, err = quad_vec(integrand, 0, np.inf, epsabs=1e-12, epsrel=1e-11)
            case["quadrature_abs_inf"] = float(la.norm(cache.F-quad, np.inf))
            case["quadrature_error_estimate"] = float(err)
            case["quadrature_seconds"] = time.perf_counter()-start
        out["cases"].append(case)
        assert case["sylvester_abs_inf"] < 1e-11
        assert case["action_abs_inf"] < 1e-10
        assert case["frechet_block_sylvester_rel_inf"] < 1e-10
        assert case["frechet_central_difference_rel_inf"] < 1e-6
        if kill == 0:
            assert abs(case["max_row_sum"]-1) < 1e-11
    print(json.dumps(out, indent=2))
    return out


def benchmark(repeats=7):
    """Reproducible kernel-only benchmark, including a reused-Schur baseline.

    Set BLAS thread environment variables before starting Python.  These are
    per-kernel timings on dense randomly generated valid subgenerators, not
    timings of the full first-passage solver and not paper-table replication.
    """
    rng = np.random.default_rng(20261204)
    alpha, T = star_ph()
    rows = []
    for s in [15, 30, 45, 60, 75, 120]:
        m = 2*s//3
        off = rng.uniform(0, 1/m, (m, m))
        np.fill_diagonal(off, 0)
        X = off-np.diag(off.sum(axis=1)+0.01)
        U = rng.uniform(0, 1, (s-m, m))
        U *= 0.9/U.sum(axis=1)[:, None]
        B = np.vstack([np.eye(m), U])
        methods = {
            "row_sylvester": lambda: ph_action_sylvester(B, X, alpha, T),
            "reused_schur": lambda: ph_action_reused_schur(B, X, alpha, T),
            "shared_star": lambda: B @ StarPhi(X).F,
            "shared_hyper": lambda: B @ HyperexponentialPhi(X).F,
        }
        timing, values = {}, {}
        for name, fun in methods.items():
            values[name] = fun()
            samples = []
            for _ in range(repeats):
                start = time.perf_counter()
                fun()
                samples.append(time.perf_counter()-start)
            timing[name] = float(np.median(samples))
        rows.append({
            "s": s, "m": m, **timing,
            "star_vs_row_speedup": timing["row_sylvester"]/timing["shared_star"],
            "star_vs_reused_speedup": timing["reused_schur"]/timing["shared_star"],
            "star_abs_error": float(la.norm(values["shared_star"]-values["row_sylvester"], np.inf)),
        })
    out = {"seed": 20261204, "repeats": repeats, "timing_statistic": "median", "cases": rows}
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.validate:
        validate()
    if args.benchmark:
        benchmark()
