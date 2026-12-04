"""Verify saved rational proof receipts without recomputing a Newton solution."""
import json
from fractions import Fraction as Q
from pathlib import Path
from rational_certificate import I,mat,mul,sub,eye,evaluate,critical_evaluate


def verify(record):
    n=len(record['center']);c=[Q(v) for v in record['center']]
    r=Q(record['radius_rational'])
    Y=mat([[Q(v) for v in row] for row in record['preconditioner']])
    if record.get('critical_constrained'):
        fun=critical_evaluate
    else:
        fun=lambda x:evaluate(x,Q(record['q']))
    f,J=fun(c)
    eta=max(row[0].mag() for row in mul(Y,[[z] for z in f]))
    box=[I(v-r,v+r) for v in c];_,Jbox=fun(box)
    defect=sub(eye(n),mul(Y,Jbox))
    theta=max(sum(z.mag() for z in row) for row in defect)
    assert eta==Q(record['eta_rational'])
    assert theta==Q(record['contraction_rational'])
    assert theta<1 and eta+theta*r<r
    bound=eta/(1-theta)
    assert bound==Q(record['forward_bound_rational'])
    offset=max(abs(Q.from_float(float(v))-v) for v in c)
    assert bound+offset==Q(record['binary_center_forward_bound_rational'])
    if record.get('critical_constrained'):
        a,b,u=c
        assert min(a-r,b-r,u-r,1-u-r)>0
    else:
        assert min(c[1]-r,c[2]-r,c[4]-r,c[5]-r,
                   -(c[0]+c[1]+2*r),-(c[2]+c[3]+2*r),
                   1-c[4]-c[5]-2*r)>0
    return {'q':record['q'],'critical':record.get('critical_constrained',False),
            'verified':True,'binary_center_forward_bound':float(bound+offset)}


if __name__=='__main__':
    here=Path(__file__).parent
    records=json.loads((here/'rational_certificates.json').read_text())
    records.append(json.loads((here/'critical_rational_certificate.json').read_text()))
    result=[verify(r) for r in records]
    (here/'certificate_reverification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
