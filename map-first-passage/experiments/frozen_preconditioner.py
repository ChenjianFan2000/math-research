"""Sylvester inverse of the jump-frozen derivative in Liu--Xue--Zhang.

All inputs and right-hand sides use the paper's H^{-1} normalized residual.
No SM x SM Jacobian is formed. A call to ``solve`` returns (dU, dX).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import schur, get_lapack_funcs


class FrozenDerivativeInverse:
    def __init__(self, M0, drift_b, sb, su, U, X):
        self.M0 = np.asarray(M0)
        self.sb, self.su = sb, su
        self.m = sb + su
        self.sd = U.shape[0]
        self.n = sb + self.sd
        self.Y = np.vstack((X[:sb], U))
        self.D = np.zeros((self.m, self.n))
        self.D[:sb, :sb] = np.eye(sb)
        self.D[sb:, sb:] = -M0[sb:self.m, self.m:]
        A0 = np.zeros((self.n, self.n))
        A0[:sb, :sb] = np.diag(np.asarray(drift_b))
        A0[:sb, sb:] = M0[:sb, self.m:]
        A0[sb:, sb:] = M0[self.m:, self.m:]
        self.L = A0 - self.Y @ self.D
        self.R = -X
        # Reused for all Krylov right-hand sides at this Newton point.
        self.TL, self.QL = schur(self.L, output='real')
        self.TR, self.QR = schur(self.R, output='real')
        self.trsyl = get_lapack_funcs('trsyl', (self.TL, self.TR))

    def solve(self, rhs):
        rhs = np.asarray(rhs)
        Ec = np.zeros((self.m, self.m))
        Ec[self.sb:] = -rhs[self.sb:self.m]
        rhs_bd = np.vstack((rhs[:self.sb], rhs[self.m:]))
        H = self.Y @ Ec - rhs_bd
        transformed = self.QL.T @ H @ self.QR
        T, scale, info = self.trsyl(self.TL, self.TR, transformed)
        if info != 0:
            raise np.linalg.LinAlgError(
                f"Frozen Sylvester derivative is numerically singular (info={info})")
        if scale == 0:
            raise np.linalg.LinAlgError("Zero scaling in Sylvester solve")
        # LAPACK returns L*T + T*R = scale*H, hence divide by scale.
        T = self.QL @ (T / scale) @ self.QR.T
        dU = T[self.sb:]
        dX = self.D @ T + Ec
        return dU, dX


def frozen_direction(M0, drift_b, sb, su, U, X, dU, dX):
    """Independent block implementation of the normalized derivative."""
    m = sb + su
    b = ((X @ dX + dX @ X)[:sb]
         - np.asarray(drift_b)[:, None] * dX[:sb]
         - M0[:sb, m:] @ dU)
    u = -dX[sb:] - M0[sb:m, m:] @ dU
    d = dU @ X + U @ dX - M0[m:, m:] @ dU
    return np.vstack((b, u, d))


def normalized_frozen_residual(M0, drift_b, sb, su, U, X):
    m = sb + su
    B = np.vstack((np.eye(m), U))
    result = -M0 @ B
    result[:sb] += (X @ X)[:sb] - np.asarray(drift_b)[:, None] * X[:sb]
    result[sb:m] -= X[sb:]
    result[m:] += U @ X
    return result


if __name__ == '__main__':
    import json
    from pathlib import Path
    rng = np.random.default_rng(20261204)
    results = []
    for sb, su, sd in [(1, 1, 1), (2, 1, 3), (3, 4, 2), (5, 5, 5)]:
        m, s = sb + su, sb + su + sd
        rates = rng.uniform(0, .3, (s, s))
        np.fill_diagonal(rates, 0)
        M0 = np.diag(rates.sum(1) + .5) - rates
        drift = rng.uniform(-.4, 1., sb)
        U = rng.uniform(0, .2 / m, (sd, m))
        X = rng.uniform(0, .1 / m, (m, m))
        np.fill_diagonal(X, 0)
        X -= np.diag(X.sum(1) + rng.uniform(.8, 1.4, m))
        rhs = rng.normal(size=(s, m))
        pre = FrozenDerivativeInverse(M0, drift, sb, su, U, X)
        dU, dX = pre.solve(rhs)
        reconstructed = frozen_direction(M0, drift, sb, su, U, X, dU, dX)
        err = np.linalg.norm(reconstructed-rhs) / np.linalg.norm(rhs)
        eps = 2e-6
        fd = (normalized_frozen_residual(M0, drift, sb, su,
                                        U+eps*dU, X+eps*dX)
              - normalized_frozen_residual(M0, drift, sb, su,
                                          U-eps*dU, X-eps*dX)) / (2*eps)
        fd_err = np.linalg.norm(fd-reconstructed) / np.linalg.norm(reconstructed)
        results.append(dict(sb=sb, su=su, sd=sd,
                            relative_inverse_residual=float(err),
                            central_difference_error=float(fd_err)))
    out = Path(__file__).resolve().parents[1] / 'analysis' / 'frozen_preconditioner_check.json'
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
