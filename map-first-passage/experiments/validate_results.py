"""Check numerical claims and independent directional derivatives."""
from pathlib import Path
import json
import sys
import numpy as np
import scipy.linalg as la
from map_solvers import make_model, infnorm

ROOT = Path(__file__).resolve().parents[1]


def main():
    rng = np.random.default_rng(20261204)
    records = []
    for kind in ['star', 'exponential', 'point']:
        mo = make_model(3, 9, kind=kind)
        m = mo.m
        X = rng.uniform(.0, .1, (m,m)); np.fill_diagonal(X, 0.)
        X -= np.diag(X.sum(1)+.3)
        U = rng.uniform(.0, .1, (mo.sd,m))
        dX, dU = rng.normal(size=X.shape), rng.normal(size=U.shape)
        eps = 1e-6
        exact = mo.jvp(U, X, dU, dX, mo.kernel(X))
        finite = (mo.residual(U+eps*dU,X+eps*dX,physical=False)
                 -mo.residual(U-eps*dU,X-eps*dX,physical=False))/(2*eps)
        error = infnorm(exact-finite)/infnorm(exact)
        assert error < 1e-7, (kind, error)
        records.append(dict(kind=kind, full_residual_jvp_central_difference_relative_inf=error))
    counts = {}
    max_res, max_disagreement = 0., 0.
    for suite in ['paper','nearcritical','nonph','random','ablation']:
        data = json.loads((ROOT/'output/results'/f'{suite}.json').read_text())
        counts[suite] = len(data['rows'])
        for r in data['rows']:
            assert r['converged'], r
            assert r['residual_independent'] < 2e-12, r
            assert r['min_u'] >= -2e-12 and r['min_offdiag'] >= -2e-12, r
            assert r['max_x_rowsum'] <= 2e-12 and r['max_u_rowsum'] <= 1+2e-12, r
            assert r['spectral_abscissa'] <= 2e-11, r
            max_res = max(max_res, r['residual_independent'])
            max_disagreement = max(max_disagreement, r['reference_error'])
    out = dict(seed=20261204, derivative_checks=records, validated_row_counts=counts,
               total_comparisons=sum(counts.values()), max_independent_residual=max_res,
               max_cross_algorithm_disagreement=max_disagreement,
               note='Agreement is not a rigorous forward-error bound; genuine forward errors are only reported against exact scalar or 80-digit mixed references.')
    (ROOT/'output/results/validation.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
