"""Check why original downward drift and killing must survive PH embedding.

A two-state MAP with no jumps is a limiting case of the embedding formula.
Q=[[-1,1],[1,-1]], mu=(1,-2), sigma2=(0,0), q=0.1.
The exact admissible solution is U=0.4, Lambda=-0.7.
"""
import json
from pathlib import Path

import numpy as np

from boundary_audit import adda


def run():
    Q = np.array([[-1.0, 1.0], [1.0, -1.0]])
    q, mu = 0.1, np.array([1.0, -2.0])
    cases = {
        "correct_all_original_drifts_and_killing":
            (q * np.eye(2) - Q) / np.abs(mu)[:, None],
        "incorrect_replace_original_downward_drift_by_minus_one":
            q * np.eye(2) - Q,
        "incorrect_killing_only_in_upward_state":
            (np.diag([q, 0.0]) - Q) / np.abs(mu)[:, None],
    }
    results = {}
    for label, M in cases.items():
        output = adda(M, np.array([]), 0, 1, 1, improved=True)
        U, X = np.array(output["U"]), np.array(output["Lambda"])
        S = np.vstack([np.eye(1), U])
        F = -mu[:, None] * (S @ X) + (Q - q * np.eye(2)) @ S
        output["residual_in_original_model_inf"] = float(np.linalg.norm(F, np.inf))
        output["error_in_U"] = float(np.linalg.norm(U - 0.4, np.inf))
        output["error_in_Lambda"] = float(np.linalg.norm(X + 0.7, np.inf))
        results[label] = output
    Path(__file__).with_name("embedding_typo_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
