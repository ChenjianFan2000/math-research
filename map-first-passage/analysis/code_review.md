# Independent implementation and benchmark review

Reviewed `experiments/map_solvers.py`, `experiments/run_benchmarks.py`, `experiments/frozen_preconditioner.py`, `experiments/ph_kernels.py`, and the completed `output/results/paper.csv`. No public implementation files were edited by this reviewer. Review was predominantly algebraic/static; one tiny negative-drift guard call was executed, and no competing heavy benchmark was run.

## Checked mathematical consistency

- The ADDA A/B/C/D blocks, alpha/beta initialization, and simultaneous four-matrix update match Algorithm 1. Dense inverses are consistently implemented by solves. The safe shift agrees with the printed choice whenever delta>0 and changes only the pathological strict-shift cases.
- Algorithm 2 starts with the correct finite M0, then modifies only the first m columns by the integrated jump block. This exactly realizes the frozen right-hand side because `[J,0] [I;U]=J`.
- `MAPModel.C=Qbar-diag(lambda)-q*I_s` includes killing in all original states. H retains the original down-state speeds. The full PH fluid embedding retains original-state rows before appending velocity -1 artificial states. Thus the implementation correctly fixes the dimensional/normalization omissions in the printed equation (6.4).
- The normalized frozen residual, multiplication by H for the original physical residual, and the complete Jacobian-vector product are consistent with equation (1.4).
- Using M0 in the frozen derivative preconditioner is correct even when the current LQME uses Mk: all altered columns are the first m columns and multiply the constant identity block, so they contribute no derivative through U.
- The Sylvester elimination in `FrozenDerivativeInverse` has the correct signs. The reused LAPACK scaling is undone by dividing by `scale`, as required by TRSYL's equation.
- StarPhi's rational elimination and Frechet derivative are correct. In particular, `-dA[E]=E+sum(p_i*q_i*R_i*E*R_i)`. The real-Schur cached baseline's use of the Schur form of X.T and `tranb='T'` is consistent.
- The exact critical mixed-model residual, analytic reduced Jacobian, and high-precision reference equations in `analysis/critical_mixed.py` agree with one another.

## Benchmark fairness

The code uses the same language/runtime, one BLAS thread, common physical residual tolerance for the iterative comparisons, randomized method order per repeat, median of repeated wall-clock runs, and a generic Schur-cached PH baseline in addition to the weaker independent-Sylvester baseline. Model construction and final independent verification are outside each timed solve for all methods. Newton's two ADDA startup solves and its line-search/kernel/preconditioner work are inside its timer. This is a credible comparison.

The printed Q ambiguity has been preserved rather than silently altered, and conservative variants are separately named. It remains necessary to call the experiment a reconstruction from the published algorithm, not execution of author code or reproduction of the original MATLAB hardware timings.

## Reporting issues to resolve or qualify

1. **Reference discrepancy is not verified forward error.** `reference_error` and `probability_at_level1_error` measure agreement against fluid embedding, or against the baseline fixed-point answer for non-PH cases. The fluid method has zero error by construction of this statistic. Label these as discrepancies/consistency checks. Only the exact and 80-digit special cases support a direct forward-error claim.

2. **Fluid's stopping metadata differs.** `fluid_embedding` returns on the ADDA step criterion and marks convergence true; it does not itself impose the physical residual criterion. The completed paper rows all pass the independent physical residual check, but the environment string saying all algorithms stop at that residual is too broad. Describe fluid as using the tight ADDA step tolerance with an independent post-check.

3. **Newton startup count should be explicit.** The CSV currently shows `adda_steps=0` for Newton, since its returned info does not count startup inner iterations. It actually performs two initial Algorithm-2 LQME solves, and the times include them. `newton_steps` should be described as Newton updates after two startup solves.

4. **Outputs should be rejected/flagged if final verification fails.** The harness retains `converged=False` outputs and marks the fluid routine true before its residual check. Completed paper data do not expose a failure. For reproducible future use, aggregate acceptance should require successful solver status, independent residual, and feasibility tolerance. Each repeat is deterministic, but only the last repeat's matrices are audited; this should be noted if claiming repeatwise accuracy checks.

5. **Current verified distribution scope is shared-law jumps.** The implementation evaluates B[I;U]phi(X): every nonzero jump rate shares a single common star-PH, Exp(1), or size-1 deterministic law. The preconditioner can extend beyond this class, and the general Frechet formulation applies more broadly, but arbitrary distinct distributions for individual i,j pairs have not been implemented or numerically tested here.

6. **Do not infer universal complexity or uniform speedup from five sizes.** Dense Newton Krylov stores the PH resolvents and an Arnoldi basis in addition to Sylvester factors; its cost also depends on Krylov counts and conditioning. For s=15, the common-rational fixed-point kernel is marginally slower than the Schur-cached one, which is an honest counterexample to a blanket kernel-speedup statement.

7. **Local quadratic convergence remains conditional.** The outer Newton code uses a small floor in forcing accuracy, checks line-search feasibility, and may fall back to a fixed-point step. Its docstring correctly avoids claiming global convergence. The theorem needs an invertible full/restricted Jacobian, a sufficiently accurate linear solve, and eventual acceptance of full Newton steps. The critical reduced example verifies these properties in one concrete case, not every critical MAP.

## Defects identified and already fixed during review

The first version of `constrained=True` checked q=0 and conservative Q but not nonnegative asymptotic drift; it also divided by zero for any empty-probability row in the startup U. The latest inspected version checks kappa using the actual stationary distribution and common mean-one jump laws, rejects negative kappa, and initializes zero rows before normalization. A tiny Example-2 s=3 case has kappa=-1/3 and now raises the expected `ValueError('Conservation constraints require nonnegative drift')`.

## Completed paper data snapshot

All 25 saved method/size results have independent physical residual below 1e-12 and admissible computed structures. At s=75 the median seconds are:

| Method | Seconds |
|---|---:|
| Algorithm 2, per-row Sylvester | 4.467853546 |
| Algorithm 2, cached Schur | 0.535832569 |
| Algorithm 2, shared rational kernel | 0.378720102 |
| Full PH embedding | 1.229047551 |
| Preconditioned Newton Krylov | 0.055901134 |

The primary comparison should use the strongest same-language fixed-point baseline: 6.78x at s=75. The ratios to the full embedding (22.0x) and independent-Sylvester baseline (79.9x) are useful secondary comparisons, clearly labeled. Newton uses four updates after two startup solves; the fixed-point method uses 73 LQME solves. These are measurements from this machine, not universal constants.
