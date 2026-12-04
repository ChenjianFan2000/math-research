"""Independent checks of Algorithm 1's shift at zero and tiny diagonal M.

Run with: OPENBLAS_NUM_THREADS=1 python analysis/boundary_audit.py
No dependency on the main experiment implementation.
"""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
from scipy.linalg import solve


def shift(e, a, improved=False, reference_scale=1.0, eta=1.1):
    e, a = np.asarray(e), np.asarray(a)
    if not improved:
        return eta * (-e + np.sqrt(e * e + 4 * a)) / 2
    radius = np.hypot(e, 2 * np.sqrt(a))
    root = np.empty_like(e)
    for i, (ei, ai, ri) in enumerate(zip(e, a, radius)):
        if ei >= 0:
            root[i] = 0.0 if ai == 0 else 2 * ai / (ri + ei)
        else:
            root[i] = (ri - ei) / 2
    # reference_scale > 0 has the same units as e (inverse additive level).
    # A floor applies only where the multiplicative choice is too small.
    return np.maximum(eta * root, (eta - 1) * reference_scale)


def adda(M, e, sb, su, sd, improved=False, reference_scale=1.0, tol=1e-14):
    m, n = sb + su, sb + sd
    b, u, d = slice(0, sb), slice(sb, m), slice(m, m + sd)
    delta = shift(e, np.diag(M)[b], improved, reference_scale)
    D = np.zeros((m, n))
    D[b, b] = np.eye(sb)
    D[u, sb:] = -M[u, d]
    A = np.zeros((n, n))
    A[:sb, :sb] = np.diag(e + delta)
    A[:sb, sb:] = M[b, d]
    A[sb:, sb:] = M[d, d]
    B = np.zeros((m, m))
    B[b, b] = np.diag(delta)
    B[u, :] = M[u, :m]
    C = np.zeros((n, m))
    C[:sb, :sb] = np.diag(delta * delta + e * delta) - M[b, b]
    C[:sb, sb:] = -M[b, u]
    C[sb:, :] = -M[d, :m]
    if np.max(np.diag(A)) <= 0 or np.max(np.diag(B)) <= 0:
        return {"status": "undefined_ADDA_parameter", "delta": delta.tolist(),
                "max_A_diag": float(np.max(np.diag(A))),
                "max_B_diag": float(np.max(np.diag(B)))}
    alpha, beta = 0.9 / np.max(np.diag(A)), 0.9 / np.max(np.diag(B))
    L = np.block([[np.eye(m) + alpha * B, -beta * D],
                  [-alpha * C, np.eye(n) + beta * A]])
    R = np.block([[np.eye(m) - beta * B, alpha * D],
                  [beta * C, np.eye(n) - alpha * A]])
    Z = solve(L, R)
    E, Y, X, F = Z[:m, :m], Z[:m, m:], Z[m:, :m], Z[m:, m:]
    for iteration in range(1, 150):
        IX = np.eye(n) - X @ Y
        IY = np.eye(m) - Y @ X
        En = E @ solve(IY, E)
        Fn = F @ solve(IX, F)
        Xn = X + F @ solve(IX, X @ E)
        Yn = Y + E @ solve(IY, Y @ F)
        change = np.linalg.norm(Xn - X, np.inf)
        E, F, X, Y = En, Fn, Xn, Yn
        if change <= tol * max(1.0, np.linalg.norm(X, np.inf)):
            break
    U = X[sb:]
    Lambda = D @ X - B
    S = np.vstack([np.eye(m), U])
    K = np.r_[np.ones(sb), np.zeros(su + sd)]
    V = np.r_[e, np.ones(su), -np.ones(sd)]
    residual = K[:, None] * (S @ Lambda @ Lambda) - V[:, None] * (S @ Lambda) - M @ S
    return {"status": "computed", "delta": delta.tolist(), "iterations": iteration,
            "U": U.tolist(), "Lambda": Lambda.tolist(),
            "lqme_residual_inf": float(np.linalg.norm(residual, np.inf))}


def run():
    cases = [
        {"case": "scalar_Brownian_positive_drift_q0", "M": [[0.0]], "e": [1.0],
         "sb": 1, "su": 0, "sd": 0, "exact_Lambda": [[0.0]]},
        {"case": "scalar_Brownian_positive_drift_q1e-20", "M": [[1e-20]], "e": [1.0],
         "sb": 1, "su": 0, "sd": 0, "exact_Lambda": [[-1e-20]]},
        {"case": "reducible_regular_M_with_down_state", "M": [[0.0, 0.0], [-1.0, 1.0]],
         "e": [1.0], "sb": 1, "su": 0, "sd": 1,
         "exact_Lambda": [[0.0]], "exact_U": [[1.0]]},
        {"case": "scalar_Brownian_critical_q0", "M": [[0.0]], "e": [0.0],
         "sb": 1, "su": 0, "sd": 0, "exact_Lambda": [[0.0]]},
    ]
    results = []
    for case in cases:
        M, e = np.array(case["M"]), np.array(case["e"])
        entry = dict(case)
        entry["rank_M"] = int(np.linalg.matrix_rank(M))
        entry["M_rowsums"] = (M @ np.ones(len(M))).tolist()
        for variant in ["paper", "positive_stable_shift"]:
            try:
                with warnings.catch_warnings(record=True) as caught:
                    result = adda(M, e, case["sb"], case["su"], case["sd"],
                                  improved=(variant != "paper"))
                result["warnings"] = [str(w.message) for w in caught]
                if result["status"] == "computed":
                    result["Lambda_error_inf"] = float(np.linalg.norm(
                        np.array(result["Lambda"]) - np.array(case["exact_Lambda"]), np.inf))
                    if case.get("exact_U"):
                        result["U_error_inf"] = float(np.linalg.norm(
                            np.array(result["U"]) - np.array(case["exact_U"]), np.inf))
                entry[variant] = result
            except Exception as exc:
                entry[variant] = {"status": "exception", "exception": repr(exc)}
        results.append(entry)
    path = Path(__file__).with_name("boundary_audit_results.json")
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
