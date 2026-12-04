"""Independent read-only audit of the supplied MAP research package.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1.
Only research/audit outputs are written; supplied baselines remain unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
import scipy.linalg as la
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "experiments"))
from map_solvers import MAPModel, make_model, fixed_point, fluid_embedding, newton_krylov, adda_lqme
from ph_kernels import StarPhi, star_ph, ph_matrix
from frozen_preconditioner import FrozenDerivativeInverse


def norm(a):
    return float(la.norm(a, np.inf)) if a.size else 0.


def independent_ph_function(X, alpha, T):
    """One direct Kronecker solve, independent of supplied kernel routines."""
    l, m = len(alpha), len(X)
    t = -T @ np.ones(l)
    left = np.kron(np.eye(m), T) + np.kron(X.T, np.eye(l))
    W = la.solve(left, -np.kron(np.eye(m), t[:, None]), check_finite=False)
    # Each m-column rhs block corresponds to a source row of I_m.
    result = np.empty((m, m))
    for i in range(m):
        result[i] = alpha @ W[:, i].reshape(l, m, order="F")
    return result


def physical_residual(model, U, X):
    P = np.vstack([np.eye(model.m), U])
    if model.kind == "point":
        f = la.expm(X)
    else:
        f = independent_ph_function(X, model.alpha, model.T)
    return ((model.sigma2 / 2)[:, None] * (P @ X @ X)
            - model.mu[:, None] * (P @ X) + model.C @ P
            + model.B @ P @ f)


def reconstruct(suite, name, index):
    if suite == "paper":
        return make_model(3, [15,30,45,60,75][index])
    if suite == "ablation":
        return make_model(1 if index < 3 else 2, [15,30,60][index % 3])
    if suite == "nearcritical":
        return make_model(3, 15, q=[1e-2,1e-3,1e-4,1e-6][index], lam=1/3, conservative=True)
    if suite == "nonph":
        return make_model(3, [9,15,30][index], q=.01, lam=.3, conservative=True, kind="point")
    rng = np.random.default_rng(61204+index)
    s, sb, su = 9, 3, 3
    rates = rng.uniform(.03, .4, (s,s)); np.fill_diagonal(rates, 0.)
    Q = rates-np.diag(rates.sum(1)); jump=.4*rates
    B=jump+np.diag(rng.uniform(.05,.3,s))
    mu=np.r_[rng.uniform(-1,2,sb),rng.uniform(.2,2,su),-rng.uniform(.2,3,s-sb-su)]
    sigma2=np.r_[rng.uniform(.2,2,sb),np.zeros(s-sb)]
    return MAPModel(Q,Q-jump,B,mu,sigma2,sb,su,.03,"star",3,name)


def audit_integrity(project_root=BASE):
    """Check this repository's manifest without running numerical experiments.

    The saved audit_results.json records the original uploaded-bundle audit.
    A fresh run checks the current project instead. Original uploads are optional
    private inputs: their absence is recorded as unavailable, never as a pass.
    """
    project_root = Path(project_root)
    manifest = json.loads((project_root / "MANIFEST_SHA256.json").read_text())
    mismatches = []
    missing_files = []
    for name, expected in manifest["sha256"].items():
        path = project_root / name
        if not path.is_file():
            missing_files.append(name)
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append(name)

    paper = project_root / "upload/s10915-025-02892-3.pdf"
    external_csv = project_root / "upload/All_Main_Comparisons.csv"
    external_report = project_root / "upload/MAP_Algorithm_Improvements_ZH.md"
    expected_paper_sha = manifest["source_paper_sha256"]
    return {
        "scope": "current_project_manifest",
        "files_listed": len(manifest["sha256"]),
        "files_checked": len(manifest["sha256"]) - len(missing_files),
        "mismatches": mismatches,
        "missing_files": missing_files,
        "manifest_matches": not mismatches and not missing_files,
        "source_paper_doi": manifest.get("source_paper_doi"),
        "source_paper_sha256": expected_paper_sha,
        "source_paper_included": manifest.get("source_paper_included", False),
        "paper_sha_matches": (
            hashlib.sha256(paper.read_bytes()).hexdigest() == expected_paper_sha
            if paper.is_file() else None
        ),
        "external_csv_equals_packaged_csv": (
            external_csv.read_bytes()
            == (project_root / "output/All_Main_Comparisons.csv").read_bytes()
            if external_csv.is_file() else None
        ),
        "external_report_equals_packaged_report": (
            external_report.read_bytes()
            == (project_root / "output/MAP_Algorithm_Improvements_ZH.md").read_bytes()
            if external_report.is_file() else None
        ),
        "optional_input_status": {
            "paper": "checked" if paper.is_file() else "not_available",
            "external_csv": "checked" if external_csv.is_file() else "not_available",
            "external_report": "checked" if external_report.is_file() else "not_available",
        },
    }


def run():
    result = {"environment": {"python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__,
                              "platform":platform.platform(),"threadpools":threadpool_info()},
              "audit_date":"2026-12-04"}
    result["integrity"] = audit_integrity()
    audit_rows=[]; timing_issues=[]; repeat_count=0; raw_count=0
    for suite in ["paper","nearcritical","nonph","random","ablation"]:
        data=json.loads((BASE/f"output/results/{suite}.json").read_text())
        npz=np.load(BASE/f"output/results/{suite}_solutions.npz")
        names=list(dict.fromkeys(r["model"] for r in data["rows"]))
        for row in data["rows"]:
            idx=names.index(row["model"]); method=row["method"]
            mo=reconstruct(suite,row["model"],idx)
            U=npz[f"case{idx}_{method}_U"]; X=npz[f"case{idx}_{method}_X"]
            res=norm(physical_residual(mo,U,X))
            st=mo.structure(U,X)
            acceptance=(res<2e-12 and st["min_u"]>=-2e-12 and st["min_offdiag"]>=-2e-12
                        and st["max_x_rowsum"]<=2e-12 and st["max_u_rowsum"]<=1+2e-12)
            timings=data["details"][row["model"]]["timings"][method]
            repeat_count += row["repeats"]; raw_count+=len(timings)
            if len(timings)!=row["repeats"] or np.median(timings)!=row["seconds_median"]:
                timing_issues.append([suite,row["model"],method])
            audit_rows.append({"suite":suite,"model":row["model"],"method":method,
                "independent_physical_residual":res,"reported_residual":row["residual_independent"],
                "accepted":bool(acceptance),"reported_converged":row["converged"],**st})
    result["stored_results"]={"comparisons":len(audit_rows),"declared_repeats":repeat_count,
        "raw_timing_samples":raw_count,"timing_issues":timing_issues,
        "all_accepted":all(r["accepted"] for r in audit_rows),
        "max_independent_physical_residual":max(r["independent_physical_residual"] for r in audit_rows),
        "rows":audit_rows}

    rng=np.random.default_rng(2026120401); kernel_checks=[]; derivative_checks=[]; prec_checks=[]
    for k in range(12):
        m=2+k%4; l=2+k%7; r1=1.5+.2*k; r2=.4+.05*k
        X=rng.uniform(0,.3,(m,m)); np.fill_diagonal(X,0.)
        X -= np.diag(X.sum(1)+(.2 if k%2 else 0.))
        E=rng.normal(size=(m,m)); ker=StarPhi(X,l=l,r1=r1,r2=r2)
        alpha,T=star_ph(l=l,r1=r1,r2=r2)
        exact=independent_ph_function(X,alpha,T)
        block=np.block([[X,E],[np.zeros_like(X),X]])
        blockfun=independent_ph_function(block,alpha,T)
        kernel_checks.append({"m":m,"l":l,"conservative":k%2==0,
            "function_abs_error":norm(ker.F-exact),"frechet_rel_error":norm(ker.frechet(E)-blockfun[:m,m:])/max(1.,norm(blockfun[:m,m:])),
            "min_phi":float(ker.F.min()),"max_phi_rowsum":float(ker.F.sum(1).max())})
    for kind in ["star","exponential","point"]:
        mo=make_model(3,9,kind=kind); m=mo.m
        X=rng.uniform(0,.1,(m,m)); np.fill_diagonal(X,0.); X-=np.diag(X.sum(1)+.3)
        U=rng.uniform(0,.1,(mo.sd,m)); dX=rng.normal(size=X.shape); dU=rng.normal(size=U.shape)
        h=2e-6
        central=(physical_residual(mo,U+h*dU,X+h*dX)-physical_residual(mo,U-h*dU,X-h*dX))/(2*h)
        analytic=mo.H[:,None]*mo.jvp(U,X,dU,dX,mo.kernel(X))
        derivative_checks.append({"kind":kind,"relative_inf_error":norm(analytic-central)/norm(analytic)})
        inv=FrozenDerivativeInverse(mo.M0,mo.E,mo.sb,mo.su,U,X)
        G=rng.normal(size=(mo.s,m)); V,E=inv.solve(G)
        P=np.vstack((np.eye(m),U)); Z=np.vstack((np.zeros((m,m)),V))
        direct=(mo.sigma2/2)[:,None]*(P@(X@E+E@X))-mo.mu[:,None]*(Z@X+P@E)+mo.C@Z
        prec_checks.append({"kind":kind,"inverse_rel_error":norm(direct/mo.H[:,None]-G)/norm(G)})
    result["kernel_checks"]=kernel_checks; result["derivative_checks"]=derivative_checks;result["preconditioner_checks"]=prec_checks

    reruns=[]
    for s in [15,75]:
        mo=make_model(3,s)
        outcomes={}
        methods={"algorithm2_shared_phi":lambda:fixed_point(mo),"fluid_embedding":lambda:fluid_embedding(mo),"newton_preconditioned":lambda:newton_krylov(mo)}
        for key in methods:
            timings=[]
            for rep in range(3):
                U,X,info=methods[key]();timings.append(info["seconds"])
            outcomes[key]=(U,X)
            reruns.append({"s":s,"method":key,"seconds_samples":timings,"seconds_median":float(np.median(timings)),
                "residual":norm(physical_residual(mo,U,X)),"newton_steps":info.get("newton_steps"),"outer_steps":info.get("outer_steps"),
                "converged":info.get("converged",True)})
        Ur,Xr=outcomes["fluid_embedding"]
        for row in reruns:
            if row["s"]==s:
                U,X=outcomes[row["method"]];row["discrepancy_vs_fluid"]=max(norm(U-Ur),norm(X-Xr))
    result["selected_reruns"]=reruns

    # Two-state counterexample: original downward speed and q matter.
    Q=np.array([[-1.,1.],[1.,-1.]]);mu=np.array([1.,-2.]);q=.1
    embedding=[]
    for name,M in [("correct",(q*np.eye(2)-Q)/abs(mu)[:,None]),("wrong_down_speed",q*np.eye(2)-Q),
                   ("wrong_down_killing",(np.diag([q,0])-Q)/abs(mu)[:,None])]:
        U,X,_=adda_lqme(M,np.empty(0),0,1)
        P=np.vstack([np.eye(1),U]); R=-mu[:,None]*(P@X)+(Q-q*np.eye(2))@P
        embedding.append({"case":name,"U":U.tolist(),"X":X.tolist(),"residual_original":norm(R)})
    result["embedding_correction"]=embedding
    boundary=[]
    for safe in [False,True]:
        try:
            with np.errstate(all="raise"):
                U,X,info=adda_lqme(np.zeros((1,1)),np.ones(1),1,0,safe_shift=safe)
            boundary.append({"safe_shift":safe,"X":X.tolist(),"steps":info["steps"],"exception":None})
        except Exception as exc:
            boundary.append({"safe_shift":safe,"exception":type(exc).__name__+": "+str(exc)})
    result["zero_shift_boundary"]=boundary

    # Exact scalar iteration reimplemented from its rationalized negative root.
    x=-1.;hist=[]
    for k in range(1,1000001):
        a=-x/(1-x);xn=-2*a/(1+np.sqrt(1+2*a))
        step=abs(xn-x);x=xn
        if k in [100,1000,10000,100000]:hist.append({"iteration":k,"k_times_abs_x":k*abs(x)})
        if step<=1e-12:break
    result["critical_scalar"]={"start":-1.,"iterations":k,"step":step,"forward_error":abs(x),
        "residual":x*x*(.5+1/(1-x)),"asymptotic_checks":hist}
    mp.mp.dps=80
    def fun(a,b,u):
        r=a+b
        return a*(r/2+2-1/(1+r))-1+u/2, b*(-2+1/(1+r))+(1+u)/2,(1+1/(1+r))*(b-u*r)+mp.mpf('.5')-u
    z=mp.findroot(fun,(.4,.5,.5),tol=mp.mpf('1e-70'))
    stored=json.loads((BASE/"analysis/critical_mixed_results.json").read_text())["reference_parameters_80digits"]
    result["high_precision_reference"]={"parameters":[str(v) for v in z],
        "max_difference_from_stored":str(max(abs(z[i]-mp.mpf(stored[i])) for i in range(3))),
        "residual":str(max(abs(v) for v in fun(*z)))}

    (OUT/"audit_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    with (OUT/"audited_saved_results.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(audit_rows[0]));wr.writeheader();wr.writerows(audit_rows)
    print(json.dumps({k:v for k,v in result.items() if k not in ["stored_results","kernel_checks","environment"]},indent=2))
    print(json.dumps({"integrity":result["integrity"],"comparisons":len(audit_rows),"all_accepted":result["stored_results"]["all_accepted"],
                      "max_saved_residual":result["stored_results"]["max_independent_physical_residual"]},indent=2))

if __name__=="__main__":
    with threadpool_limits(limits=1):run()
