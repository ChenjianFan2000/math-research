# Independent audit of Liu–Xue–Zhang (2025)

Source: the supplied 29-page PDF, *Computation of First Passage of Markov Additive Processes*, DOI 10.1007/s10915-025-02892-3. Equations and page numbers below refer to that supplied PDF. This audit was performed independently of the main experiment implementation.

## 1. What the paper actually labels as algorithms

There are **two numbered algorithms**, not three. Algorithm 1 (p.15) solves a mixed LQME through an ADDA Riccati transformation. Algorithm 2 (p.16) is an outer monotone fixed-point iteration. Section 6 gives an unnumbered alternative: phase-type fluid embedding followed by Algorithm 1.

Theorems explicitly exclude quadratic convergence in the critical singular case. Theorem 1(5), p.6 gives linear rate 1/2 there. The text below Algorithm 1 and at pp.21–22 repeats this qualification.

## 2. Faithful implementable Algorithm 1

Let b=s_b, u=s_u, d=s_d, m=b+u, n=b+d; let E be the vector of the Brownian block's diagonal drift coefficient after row normalization. Split M into b/u/d blocks.

The printed scalar shift is

    delta_i = (-E_i + sqrt(E_i**2 + 4*M_bb[i,i]))/2
    Delta_i = eta1 * delta_i, eta1=1.1.

Coefficient matrices (eqs.4.4,4.8):

    D = [[I_b,       0],
         [0,     -M_ud]]                         m x n
    A = [[diag(E+Delta), M_bd],
         [0,                M_dd]]              n x n
    B = [[diag(Delta), 0],
         [M_ub,       M_uu]]                     m x m
    C = [[diag(Delta**2+E*Delta)-M_bb, -M_bu],
         [-M_db,                         -M_du]] n x m

ADDA parameters are inverse diagonal scales, not diagonal scales:

    alpha = eta2 / max(diag(A))
    beta  = eta2 / max(diag(B)), eta2=.9.

Initialize by one linear solve (never explicitly invert):

    L = [[I_m+alpha*B, -beta*D],
         [-alpha*C, I_n+beta*A]]
    R = [[I_m-beta*B, alpha*D],
         [beta*C, I_n-alpha*A]]
    [[E0,Y0],[X0,F0]] = solve(L,R)

Here Xk has dimension n x m, Yk has m x n. Every update uses the **old** four iterates simultaneously:

    En = E @ solve(I_m-Y@X, E)
    Fn = F @ solve(I_n-X@Y, F)
    Xn = X + F @ solve(I_n-X@Y, X@E)
    Yn = Y + E @ solve(I_m-Y@X, Y@F)

Extract Pi = X_final[b:,:], Lambda = D @ X_final - B. The paper's step-11 index X_(k+1), after incrementing k, is an inconsequential indexing ambiguity; use the last computed iterate.

## 3. Faithful Algorithm 2

Set S(U)=[I_m;U]. Let Q0=Q circ G({0}), lambda_i=nu_i(R). Normalize rows by

    H=diag(sigma_b**2/2, mu_u, -mu_d),
    E=mu_b/(sigma_b**2/2).

The actual finite starting calculation is

    M0 = H^(-1) [diag(lambda)+q I_s-Q0]
    (U1,X1)=Algorithm1(M0).

The formal X0=diag(-infinity) is never represented numerically. For each outer step compute

    Ktilde(U,X) = integral_0^infty B_jump(y) S(U) exp(y X) dy
    M(U,X)=H^(-1)[diag(lambda)+q I_s-Q0-[Ktilde(U,X),0_(s x d)]]

and solve its extremal LQME by Algorithm 1. It is the entire pair (U,X), not merely X, that must be fed into the integral for models with down states.

The publication specifies outer stopping max(norm_inf(Unew-U),norm_inf(Xnew-X)) <=1e-12 (eq.7.2,p.23). It does not specify a separate detailed inner stopping criterion. MATLAB `integral` is used with RelTol=1e-10, AbsTol=1e-12; `sylvester` for phase-type integration. Reported hardware/software: MATLAB R2023b on Mac mini Apple M2 Pro. These timings are historical results, not comparable wall-clock baselines for a different Python machine.

## 4. Printed examples and a material ambiguity

All examples use b=u=d=s/3, mu_i=1 on b/u, mu_i=-1 on d, sigma_i**2=1 on b and zero elsewhere.

### Example 1

Q is printed as tridiagonal with diagonal -2 and both adjacent diagonals +1. The endpoint rows have sums -1. Rendering p.23 confirms **no corner +1 entries**. Hence the printed matrix is a subgenerator, not the conservative irreducible generator assumed in the main theorem. Do not silently change its diagonal and call it a faithful reproduction.

The jump intensity matrix has 0.9 on the superdiagonal and zero elsewhere; all jump sizes Exp(1), no within-state jumps, q=0. Sizes s in {15,30,45,60,90}.

The most transparent numerical study has two named variants: (i) exactly the printed Q, interpreted as additional endpoint killing at rate 1, (ii) a conservative correction with endpoint diagonal -1. Only (i) should be labeled printed-parameter reproduction.

### Example 2

Q is the forward cycle: diagonal -1, superdiagonal +1, lower-left entry +1. This one is a true conservative irreducible generator. Jump intensity equals 1 on the superdiagonal and 0 on the wraparound transition. Jumps Exp(1), no within-state jumps, q=0, same size list. The outer M remains reducible. The paper observes X_k is upper triangular through k=d and becomes irreducible at k=d+1. This is a useful diagnostic of indexing and transition placement.

### Example 3

Printed Q is again the nonconservative tridiagonal matrix from Example 1 (visually confirmed on p.25). No jumps accompany regime transitions. Each state has compound-Poisson jump intensity lambda=.1, a common PH(alpha,T) jump-size distribution, alpha=e1, phase count l=10. Let r1=2,r2=1,c=1.5; for j=1..l-1 set a_j=(1/r1)^j,b_j=(r2/r1)^j. Then

    Ttilde[0,0]=-(c+sum(a_j))
    Ttilde[0,j]=a_j
    Ttilde[j,0]=b_j
    Ttilde[j,j]=-b_j
    scale=-alpha @ solve(Ttilde,ones(l))
    T=scale*Ttilde.

The mean is exactly 1 under this scaling. Use q=.01 and s in {15,30,45,60,75}.

For r2=1, T is symmetric negative definite and t=-T1=scale*c*e1. If T=V diag(-beta_r) V.T, then the common density is exactly a positive sum of exponentials:

    f(y)=sum(w_r*exp(-beta_r*y)),
    w_r=scale*c*V[0,r]**2,
    p_r=w_r/beta_r, sum(p_r)=1.

Its matrix transform is R(X)=sum_r w_r solve(beta_r I-X,I), and Ktilde=lambda*S(U)@R(X). This avoids repetitive solves for identical PH laws and is mathematically exact for this test distribution. It is an exploitation of shared PH structure, not a claim that the original authors did not know resolvents.

## 5. Verified shift defect and correction

The paper requires Delta_i>delta_i (4.10), but Algorithm 1 uses Delta_i=eta1*delta_i. If M_bb[i,i]=0 and E_i>=0, then delta_i=0 and the stated choice fails for every eta1. The paragraph below Algorithm 1 explicitly mentions this zero case, but its multiplicative remedy cannot fix it.

A legal complete MAP counterexample is one-state Brownian motion, sigma**2=2, positive drift mu=1, Q=[0], q=0, no jumps. Here M=[0], E=[1], rank(M)=s-1=0. The printed shift yields A=[1], B=[0], beta=.9/0 undefined. A strictly positive shift Delta=.1 gives the exact Lambda=0 in four ADDA iterations.

The stable root should be formed with hypot to avoid overflow and rationalization to avoid cancellation:

    r=hypot(E_i,2*sqrt(M_ii))
    delta=2*M_ii/(r+E_i), if E_i>=0 and M_ii>0
    delta=0,                 if E_i>=0 and M_ii=0
    delta=(r-E_i)/2,         if E_i<0.

Then enforce a genuinely positive floor, e.g. Delta=max(eta1*delta,(eta1-1)*reference_scale), with reference_scale>0 in the same units as E. This repairs well-definedness and the strict inequality mathematically. A reference-scale floor is **not** a universal componentwise relative-accuracy guarantee: it can make the final Lambda=D*Phi-B subtraction delicate for tiny killing. A production method should distinguish a mathematical floor from a numerical accuracy policy and use accurate triplet/scaled variants when componentwise accuracy is needed.

Executed independent script: `analysis/boundary_audit.py`; raw output `analysis/boundary_audit_results.json`.

| Input | Printed shift | Corrected positive shift |
|---|---|---|
| scalar M=0,E=1 | beta undefined | 4 steps, Lambda=0, residual=0 |
| regular reducible M=[[0,0],[-1,1]],E=1 | beta undefined | 5 steps, U=1,Lambda=0,residual=0 |
| scalar M=1e-20,E=1 | floating-point cancellation yields delta=0, beta undefined | 4 steps; residual=1e-20 but tiny Lambda relative accuracy is lost |
| scalar M=0,E=0 (critical) | alpha and beta undefined | 30 steps; residual 8.68035e-19, Lambda error 9.31684e-10 |

The final row demonstrates that small residual alone does not establish a small forward error at a double root. It also shows why the correction should not be advertised as solving the critical-case accuracy problem.

## 6. Section 6 printed embedding requires corrections for general inputs

Visual inspection of p.21 confirms that Qtilde_EE, an s x s matrix, is printed as Qtilde_EE-q I_m. This is dimensionally inconsistent if s_d>0. The correct block is Qtilde_EE-q I_s. Killing acts in every original state, and in no artificial phase state.

Equation (6.4) also replaces every original down-state velocity by -1 without displaying the necessary row scaling. For unnormalized coefficients, retain original drift diag(mu_b,mu_u,mu_d,-1_k). The clean approach is to form the expanded generator first and then apply the same H row normalization as Algorithm 1. Original downward rows must be divided by |mu_d| if their normalized velocities are to become -1. The paper's numerical examples use mu_d=-1 and therefore hide this issue.

The printed claim that the row-sum vector is [-q*1_m;0_(s_d+k)] would kill only upward-capable original states; the correct unnormalized vector is [-q*1_s;0_k]. State-dependent row normalization further changes those entries accordingly.

Executed independent check: `analysis/embedding_typo_audit.py`, raw output `analysis/embedding_typo_results.json`. Use Q=[[-1,1],[1,-1]], mu=(1,-2), sigma**2=0, q=.1, no jumps. The exact solution is U=.4,Lambda=-.7. Correct construction gives original residual 1.11e-16. Replacing the down drift by -1 without rescaling gives U=.6417424305,Lambda=-.4582575695 and original residual .2940833264. Killing only in the upward state gives U=.4258342613,Lambda=-.6741657387 and original residual .0425834261. Both erroneous variants solve their own altered equations to roundoff, which reinforces the need to check the original model residual.

## 7. Performance and correctness risks in any comparison

1. Compare improvements to an optimized same-language Algorithm 2 and the paper's PH embedding, not to MATLAB publication timings or numerical integration when exact phase-type evaluation is available.
2. Cache Schur factors of X across every Sylvester solve within one outer step; identical PH laws also permit sharing T factorizations. Otherwise repeated O(m^3) work may create a misleading baseline.
3. Full PH embedding can create k=sum_ij k_ij auxiliary states; ADDA stores dense matrices of dimension n=s_b+s_d+k. Its time/memory can dominate even though iteration count is quadratic. Nonnegative low-rank factorizations of shared jump kernels can sometimes reduce this exact representation.
4. Evaluate the original unnormalized F(U,X), admissibility (offdiagonal X>=0, X1<=0, U>=0,U1<=1), change norm, and an independent reference. A small normalized residual can conceal row scaling or model errors.
5. In critical problems, residual, step size and forward error differ substantially. Verify against an exact or high-precision reference, or report a conditioning estimate.
6. Outer monotonicity and extremal-branch selection are central mathematical safeguards; generic extrapolation/Newton need admissibility and residual safeguards, and do not inherit monotonicity merely by having faster local convergence.
