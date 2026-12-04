"""Reproducible tests, attempts and negative results for the frontier study."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path
import numpy as np
import scipy
import scipy.linalg as la
from threadpoolctl import threadpool_limits,threadpool_info
from lowrank_map import *

HERE=Path(__file__).parent


def reference_embedding(model):
    groups=[];N=model.s
    for fam in model.families:
        alpha,T=fam.ph();edges=np.argwhere(fam.B>0)
        groups.append((fam.B,alpha,T,edges));N+=len(alpha)*len(edges)
    Qext=np.zeros((N,N));Qext[:model.s,:model.s]=model.C
    start=model.s
    for B,alpha,T,edges in groups:
        l=len(alpha);t=-T@np.ones(l)
        for i,j in edges:
            ids=slice(start,start+l);start+=l
            Qext[i,ids]=B[i,j]*alpha;Qext[ids,j]=t;Qext[ids,ids]=T
    M=-Qext/np.r_[model.H,np.ones(N-model.s)][:,None]
    Ue,X,info=adda_lqme(M,model.E,model.sb,model.su)
    return Ue[:model.sd],X,{'expanded_states':N,**info}


def linear_tests():
    out=[];rng=np.random.default_rng(202612040)
    for i,kinds in enumerate([('exponential',),('exponential','erlang'),
                             ('exponential','point','star')]):
        model=random_model(202612040+i,s=6,ranks=(1,)*len(kinds),kinds=kinds)
        U,X,_=adda_lqme(model.M0,model.E,model.sb,model.su)
        ker=model.kernels(X);n=model.s*model.m
        red=ReducedDerivative(model,U,X,ker)
        J=np.column_stack([model.jvp(U,X,*model.unpack(v),ker).ravel() for v in np.eye(n)])
        H=np.column_stack([red.h(v) for v in np.eye(n)])
        P=red.A@H
        r=rng.normal(size=(model.s,model.m))
        delta=red.direction(r);dense=la.solve(J,-r.ravel())
        direction=rng.normal(size=n);dU,dX=model.unpack(direction)
        eps=2e-6
        fd=(model.residual(U+eps*dU,X+eps*dX)-model.residual(U-eps*dU,X-eps*dX))/(2*eps)
        exact=model.jvp(U,X,dU,dX,ker)
        # Compare every matrix-function derivative with a larger block evaluation.
        block=np.block([[X,dX],[np.zeros_like(X),X]])
        block_errors=[]
        for fam,kernel in zip(model.families,ker):
            val=fam.kernel(block).F[:model.m,model.m:]
            block_errors.append(float(la.norm(val-kernel.frechet(dX),np.inf)))
        nonzeros=sorted(la.eigvals(P),key=lambda z:abs(z),reverse=True)[:model.feedback_size]
        eig_core=la.eigvals(red.C)
        spectral=max(min(abs(z-eig_core)) for z in nonzeros)
        # Factor-gauge experiment: a signed low-rank factorization need not preserve
        # entrywise nonnegativity of the reduced core, despite the identical model.
        source_rank=model.feedback_size//model.m
        source_gauge=np.eye(source_rank)
        if source_rank>=2:source_gauge[0,1]=30.
        gauge=np.kron(source_gauge,np.eye(model.m))
        signed_core=la.solve(gauge,red.C@gauge)
        # Truncated positive Neumann directions preserve nonnegative linear residual.
        b=model.pack(*red.frozen.solve(-model.residual(U,X,ker)))
        d=b.copy();neumann=[]
        exact_newton=red.direction(model.residual(U,X,ker))
        for j in range(8):
            du,dx=model.unpack(d)
            linear=model.residual(U,X,ker)+model.jvp(U,X,du,dx,ker)
            neumann.append({'terms':j+1,'min_direction':float(d.min()),
                            'min_remaining_exact_direction':float((exact_newton-d).min()),
                            'min_linear_residual':float(linear.min()),
                            'linear_residual_inf':float(la.norm(linear,np.inf))})
            d=b+P@d
        out.append({'laws':kinds,'full_size':n,'feedback_size':model.feedback_size,
                    'relative_direction_error':float(la.norm(delta-dense)/la.norm(dense)),
                    'linear_equation_residual':float(la.norm(J@delta+r.ravel(),np.inf)),
                    'jvp_finite_difference_relative':float(la.norm(fd-exact)/la.norm(exact)),
                    'block_frechet_errors':block_errors,'core_spectrum_match':float(spectral),
                    'feedback_numeric_rank':int(np.linalg.matrix_rank(P)),
                    'source_gauge_dimension':source_rank,
                    'signed_gauge_min_core':float(signed_core.min()),
                    'neumann':neumann,**red.diagnostics()})
    return out


def random_sweep(count=120):
    out=[]
    for i in range(count):
        seed=202612100+i;s=[3,6,9,12][i%4]
        lawsets=[('exponential',),('exponential','erlang'),
                 ('exponential','point'),('erlang','star','point')]
        kinds=lawsets[(i//4)%4]
        ranks=tuple([1+(i%11==0)]*len(kinds))
        q=10.**(-1-(i%5))
        model=random_model(seed,s,ranks,kinds,q)
        rec={'seed':seed,'s':s,'q':q,'laws':kinds,'rank_factors':ranks,
             'full_size':s*model.m,'feedback_size':model.feedback_size}
        try:
            U,X,info=solve(model,'reduced',full_steps=True,tol=1e-12)
            Jchecks=[h for h in info['history'] if 'rho_core' in h]
            rec.update(converged=info['converged'],steps=info['steps'],seconds=info['seconds'],
                residual_independent=infnorm(model.residual(U,X,physical=True,independent=True)),
                maximum_rho=max(h['rho_core'] for h in Jchecks),
                minimum_A=min(h['min_A'] for h in Jchecks),
                minimum_core=min(h['min_core'] for h in Jchecks),
                minimum_direction=min(h['min_direction'] for h in Jchecks),
                minimum_iterate_residual=min(h['min_residual'] for h in info['history']),
                **model.structure(U,X))
            if i<32 and s<=6:
                if all(k!='point' for k in kinds):
                    Ur,Xr,ref=reference_embedding(model)
                    rec['reference']='per-edge multi-PH fluid embedding'
                    rec['reference_states']=ref['expanded_states']
                else:
                    Ur,Xr,ref=solve(model,'dense',tol=3e-14)
                    rec['reference']='full dense Newton'
                rec['reference_difference']=max(infnorm(U-Ur),infnorm(X-Xr))
            if not info['converged']:rec['history']=info['history']
        except Exception as ex:
            rec.update(converged=False,error=f'{type(ex).__name__}: {ex}')
        out.append(rec)
        if (i+1)%20==0:print('random cases',i+1,'/',count,flush=True)
    return out


def timings(repeats=3):
    cases=[]
    # Dense Jacobian is a correctness/comparison baseline, not the strongest baseline.
    for s,kinds in [(6,('exponential',)),(15,('exponential',)),
                    (30,('exponential',)),(30,('exponential','erlang')),
                    (60,('exponential','erlang'))]:
        model=random_model(202612300+s+len(kinds),s,(1,)*len(kinds),kinds,.03)
        methods=['reduced','gmres']+(['dense'] if s<=30 else [])
        records={meth:[] for meth in methods};last={}
        rng=np.random.default_rng(20261204+s)
        for rep in range(repeats):
            for meth in rng.permutation(methods):
                U,X,inf=solve(model,meth,full_steps=False)
                records[meth].append(inf['seconds']);last[meth]=inf
        cases.append({'s':s,'laws':kinds,'full_size':s*model.m,'feedback_size':model.feedback_size,
                      'timings':records,'median':{k:float(np.median(v)) for k,v in records.items()},
                      'steps':{k:v['steps'] for k,v in last.items()},
                      'gmres_max_iterations':max(h.get('gmres_iterations',0) for h in last['gmres']['history'])})
        print('timing s',s,kinds,cases[-1]['median'],flush=True)
    return cases


def counterexamples():
    # Scalar q>0, drift below jump mean; x=0 is feasible but not a lower solution.
    mu,lam,q=1.,2.,.1;x=0.
    F=.5*x*x-mu*x-lam-q+lam/(1-x)
    derivative=x-mu+lam/(1-x)**2
    step=-F/derivative
    # A norm-small inexact correction can have a negative tiny component.
    exact=np.array([1.,1e-16]);approx=np.array([1.,-1e-12])
    # Stochastic ordering of jumps does not imply entrywise matrix-kernel ordering.
    X=np.array([[-1.,1.],[0.,0.]])
    difference=la.expm(2*X)-la.expm(X)
    critical_x=-1e-8
    critical_residual=critical_x**2*(.5+1/(1-critical_x))
    masses=np.array([16/25,9/25]);sizes=np.array([.25,7/3])
    return {'arbitrary_feasible_newton_start':{'sigma2':1,'mu':mu,'lambda':lam,
             'q':q,'x':x,'F':F,'derivative':derivative,'newton_next':step,
             'violates_subgenerator':bool(step>0)},
            'normwise_inexactness_not_positivity':{'exact':exact.tolist(),
             'approximate':approx.tolist(),'relative_error':float(la.norm(exact-approx)/la.norm(exact))},
            'jump_stochastic_order_not_entrywise_phi_order':{'X':X.tolist(),
             'e_2X_minus_e_X':difference.tolist(),
             'has_both_signs':bool(difference.min()<0 and difference.max()>0)},
            'critical_residual_not_forward_error':{'x':critical_x,'true_root':0.,
             'residual_stable':critical_residual,'forward_error':abs(critical_x)},
            'matching_two_moments_not_matching_kernel':{'sizes':sizes.tolist(),
             'masses':masses.tolist(),'mean':float(masses@sizes),
             'second_moment':float(masses@(sizes**2)),
             'two_point_phi_at_minus_one':float(masses@np.exp(-sizes)),
             'exponential_phi_at_minus_one':.5}}


def shared_source_test():
    original=random_model(202612888,s=9,ranks=(1,1,1),kinds=('exponential','erlang','point'))
    common=original.families[0].left
    families=[JumpFamily(common.copy(),f.right.copy(),f.kind,f.rate,f.order,f.size)
              for f in original.families]
    model=MultiKernelMAP(original.Q0,original.mu,original.sigma2,original.sb,original.su,
                         original.q,families,'shared_source_three_laws')
    U,X,info=solve(model,'reduced')
    Ur,Xr,ref=solve(model,'dense')
    return {'s':model.s,'m':model.m,'law_count':3,'full_size':model.s*model.m,
            'unmerged_feedback_size':model.m*3,'actual_feedback_size':model.feedback_size,
            'steps':info['steps'],'residual':infnorm(model.residual(U,X,physical=True,independent=True)),
            'dense_difference':max(infnorm(U-Ur),infnorm(X-Xr))}


def main():
    env={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
         'platform':platform.platform(),'threadpools':threadpool_info(),
         'note':'All timings newly executed; no synthetic measurements. Floating tests are not formal certificates.'}
    result={'environment':env,'linear_tests':linear_tests(),'counterexamples':counterexamples(),
            'shared_source':shared_source_test()}
    (HERE/'frontier_results.json').write_text(json.dumps(result,indent=2))
    result['random_sweep']=random_sweep()
    (HERE/'frontier_results.json').write_text(json.dumps(result,indent=2))
    result['timings']=timings()
    (HERE/'frontier_results.json').write_text(json.dumps(result,indent=2))
    print('Saved',HERE/'frontier_results.json',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
