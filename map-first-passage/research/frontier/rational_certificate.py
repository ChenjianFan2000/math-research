"""A rigorous rational-interval forward-error certificate for a 3-state MAP.

Every enclosure operation below uses Python Fraction, i.e. exact integer
arithmetic. Floating-point Newton supplies only a proposed center and an
approximate inverse; they are converted to exact rationals before verifying
the contraction inequalities. This is not a float 'condition estimate'.

Model: Q_ii=-1,Q_ij=1/2; mu=(2,2,-1); sigma²=(1,0,0);
independent Exp(1) downward jumps of rate 1 in every phase; q>0.
Unknown y=(X00,X01,X10,X11,U0,U1), full unscaled residual.
"""
from __future__ import annotations

from fractions import Fraction as Q
from pathlib import Path
import json
import sys
import numpy as np
import scipy.linalg as la

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments'))
from map_solvers import MAPModel,newton_krylov


class I:
    __slots__=('lo','hi')
    def __init__(self,lo=0,hi=None):
        if isinstance(lo,I):self.lo,self.hi=lo.lo,lo.hi;return
        self.lo=Q(lo);self.hi=Q(lo if hi is None else hi)
        if self.lo>self.hi:raise ValueError('reversed interval')
    def __add__(self,o):
        o=I(o);return I(self.lo+o.lo,self.hi+o.hi)
    __radd__=__add__
    def __neg__(self):return I(-self.hi,-self.lo)
    def __sub__(self,o):return self+-I(o)
    def __rsub__(self,o):return I(o)+-self
    def __mul__(self,o):
        o=I(o);v=[self.lo*o.lo,self.lo*o.hi,self.hi*o.lo,self.hi*o.hi]
        return I(min(v),max(v))
    __rmul__=__mul__
    def inv(self):
        if self.lo<=0<=self.hi:raise ZeroDivisionError('interval crosses zero')
        return I(1/self.hi,1/self.lo)
    def __truediv__(self,o):return self*I(o).inv()
    def __rtruediv__(self,o):return I(o)*self.inv()
    def mag(self):return max(abs(self.lo),abs(self.hi))


def mat(v):return [[I(a) for a in row] for row in v]
def zeros(n,m):return mat([[0]*m for _ in range(n)])
def eye(n):return mat([[int(i==j) for j in range(n)] for i in range(n)])
def add(A,B):return [[a+b for a,b in zip(ar,br)] for ar,br in zip(A,B)]
def neg(A):return [[-a for a in row] for row in A]
def sub(A,B):return add(A,neg(B))
def scale(a,A):return [[a*v for v in row] for row in A]
def mul(A,B):
    return [[sum((A[i][k]*B[k][j] for k in range(len(B))),I())
             for j in range(len(B[0]))] for i in range(len(A))]
def inv2(A):
    d=A[0][0]*A[1][1]-A[0][1]*A[1][0]
    return [[A[1][1]/d,-A[0][1]/d],[-A[1][0]/d,A[0][0]/d]]


def evaluate(y,q,with_jacobian=True):
    y=[I(v) for v in y]
    X=[y[:2],y[2:4]];U=[y[4:]]
    P=eye(2)+U
    phi=inv2(sub(eye(2),X))
    C=mat([[-2-q,Q(1,2),Q(1,2)],
           [Q(1,2),-2-q,Q(1,2)],[Q(1,2),Q(1,2),-2-q]])
    F=add(mul(C,P),mul(P,phi))
    X2=mul(X,X)
    F[0]=[F[0][j]+Q(1,2)*X2[0][j]-2*X[0][j] for j in range(2)]
    F[1]=[F[1][j]-2*X[1][j] for j in range(2)]
    ux=mul(U,X)[0]
    F[2]=[F[2][j]+ux[j] for j in range(2)]
    fv=sum(F,[])
    if not with_jacobian:return fv
    columns=[]
    for k in range(6):
        d=[I(int(j==k)) for j in range(6)]
        E=[d[:2],d[2:4]];V=[d[4:]];Z=zeros(2,2)+V
        jp=mul(C,Z)
        jp=add(jp,add(mul(Z,phi),mul(P,mul(mul(phi,E),phi))))
        xp=add(mul(X,E),mul(E,X))
        jp[0]=[jp[0][j]+Q(1,2)*xp[0][j]-2*E[0][j] for j in range(2)]
        jp[1]=[jp[1][j]-2*E[1][j] for j in range(2)]
        up=add(mul(V,X),mul(U,E))[0]
        jp[2]=[jp[2][j]+up[j] for j in range(2)]
        columns.append(sum(jp,[]))
    J=[[columns[j][i] for j in range(6)] for i in range(6)]
    return fv,J


def proof_record(q_text,tol=1e-14):
    q=Q(q_text)
    phase=np.full((3,3),.5);np.fill_diagonal(phase,-1.)
    model=MAPModel(phase,phase,np.eye(3),np.array([2.,2.,-1.]),
                   np.array([1.,0.,0.]),1,1,float(q),'exponential')
    U,X,info=newton_krylov(model,dense=True,tol=tol,maxiter=100)
    center=np.vstack((X,U)).ravel()
    c=[Q(str(float(v))) for v in center]
    f0,J0=evaluate(c,q)
    Jf=np.array([[float(z.lo) for z in row] for row in J0])
    inv=la.inv(Jf)
    Y=mat([[Q(str(float(v))) for v in row] for row in inv])
    af=mul(Y,[[z] for z in f0])
    eta=max(row[0].mag() for row in af)
    # Powers of ten yield simple auditable rational box radii.
    exponents=list(range(-16,-1))
    attempts=[]
    for exponent in exponents:
        radius=Q(10)**exponent
        if radius<=eta:continue
        box=[I(v-radius,v+radius) for v in c]
        _,Jbox=evaluate(box,q)
        defect=sub(eye(6),mul(Y,Jbox))
        contraction=max(sum(z.mag() for z in row) for row in defect)
        accepted=contraction<1 and eta+contraction*radius<radius
        attempts.append({'radius':float(radius),'contraction':float(contraction),
                         'self_map':accepted})
        if accepted:
            margin_min=min(c[1]-radius,c[2]-radius,c[4]-radius,c[5]-radius,
                           -(c[0]+c[1]+2*radius),-(c[2]+c[3]+2*radius),
                           1-(c[4]+c[5]+2*radius))
            bound=eta/(1-contraction)
            binary_offset=max(abs(Q.from_float(float(v))-v) for v in c)
            return {'q':q_text,'certified':True,'exact_rational_arithmetic':True,
                    'center':[str(v) for v in c],'preconditioner':[[str(z.lo) for z in row] for row in Y],
                    'radius_rational':str(radius),'contraction_rational':str(contraction),
                    'eta_rational':str(eta),'forward_bound_rational':str(bound),
                    'radius':float(radius),'eta':float(eta),'contraction':float(contraction),
                    'forward_bound':float(bound),'physical_box':margin_min>0,
                    'binary_center_offset_rational':str(binary_offset),
                    'binary_center_forward_bound_rational':str(bound+binary_offset),
                    'binary_center_forward_bound':float(bound+binary_offset),
                    'physical_box_margin':float(margin_min),
                    'float_residual':float(la.norm(model.residual(U,X),np.inf)),
                    'newton_steps':info['newton_steps'],'attempts':attempts,
                    'note':'Bound uses the entrywise max norm of y, not a row-sum matrix norm.'}
    return {'q':q_text,'certified':False,'eta':float(eta),'attempts':attempts}


def critical_evaluate(parameters,with_jacobian=True):
    a,b,u=[I(v) for v in parameters]
    full=[-a,a,b,-b,u,1-u]
    f,J=evaluate(full,Q(0))
    indices=[0,2,4]
    T=mat([[-1,0,0],[1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
    smallJ=mul([J[i] for i in indices],T)
    return [f[i] for i in indices],smallJ


def critical_proof_record():
    from scipy.optimize import root
    def ff(p):
        vals,_=critical_evaluate([Q(str(float(v))) for v in p])
        return np.array([float(v.lo) for v in vals])
    def jj(p):
        _,J=critical_evaluate([Q(str(float(v))) for v in p])
        return np.array([[float(v.lo) for v in row] for row in J])
    solution=root(ff,[.2,.8,.4],jac=jj,tol=1e-12)
    # Refine the independent double candidate once before certification.
    params=solution.x-la.solve(jj(solution.x),ff(solution.x))
    c=[Q(str(float(v))) for v in params]
    f0,J0=critical_evaluate(c)
    inv=la.inv(np.array([[float(z.lo) for z in row] for row in J0]))
    Y=mat([[Q(str(float(v))) for v in row] for row in inv])
    eta=max(row[0].mag() for row in mul(Y,[[v] for v in f0]))
    for exponent in range(-18,-1):
        radius=Q(10)**exponent
        if radius<=eta:continue
        box=[I(v-radius,v+radius) for v in c]
        _,Jbox=critical_evaluate(box)
        defect=sub(eye(3),mul(Y,Jbox))
        contraction=max(sum(z.mag() for z in row) for row in defect)
        if contraction<1 and eta+contraction*radius<radius:
            margin=min(c[0]-radius,c[1]-radius,c[2]-radius,1-c[2]-radius)
            bound=eta/(1-contraction)
            binary_offset=max(abs(Q.from_float(float(v))-v) for v in c)
            return {'q':'0','critical_constrained':True,'certified':True,
                    'exact_rational_arithmetic':True,'center':[str(v) for v in c],
                    'center_decimal':[float(v) for v in c],
                    'preconditioner':[[str(z.lo) for z in row] for row in Y],
                    'radius_rational':str(radius),'contraction_rational':str(contraction),
                    'eta_rational':str(eta),'forward_bound_rational':str(bound),
                    'radius':float(radius),'eta':float(eta),'contraction':float(contraction),
                    'forward_bound':float(bound),'physical_box':margin>0,
                    'binary_center_offset_rational':str(binary_offset),
                    'binary_center_forward_bound_rational':str(bound+binary_offset),
                    'binary_center_forward_bound':float(bound+binary_offset),
                    'physical_box_margin':float(margin),
                    'reduced_residual_decimal':float(max(v.mag() for v in f0)),
                    'note':'Bound applies to max(|da|,|db|,|du|), also max-entry norm of (dX,dU). Full original residual follows from exact F*1=0 on the constraint manifold.'}
    return {'q':'0','critical_constrained':True,'certified':False,'eta':float(eta)}


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--q',nargs='*',default=['0.1','0.001','0.000001','0.000000000001'])
    p.add_argument('--critical-only',action='store_true')
    args=p.parse_args()
    records=[]
    for q in ([] if args.critical_only else args.q):
        rec=proof_record(q)
        records.append(rec)
        print({k:rec[k] for k in ['q','certified','radius','contraction','forward_bound','float_residual','physical_box'] if k in rec},flush=True)
        (Path(__file__).parent/'rational_certificates.json').write_text(json.dumps(records,indent=2))
    critical=critical_proof_record()
    (Path(__file__).parent/'critical_rational_certificate.json').write_text(json.dumps(critical,indent=2))
    print({k:critical[k] for k in ['q','critical_constrained','certified','radius','contraction','forward_bound','physical_box'] if k in critical},flush=True)
