"""Reproduce the exact nonlinear source-dimension reduction experiments."""
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
from lowrank_map import random_model,source_newton,solve,infnorm


def main():
    rows=[]
    for i in range(16):
        kinds=[('exponential',),('exponential','erlang'),('point','star')][i%3]
        mo=random_model(202614000+i,s=[3,6,9,15][i%4],ranks=(1,)*len(kinds),
                        kinds=kinds,q=10.**(-1-i%4))
        U,X,inf=source_newton(mo)
        Ur,Xr,ref=solve(mo)
        rows.append({'seed':202614000+i,'s':mo.s,'laws':kinds,'full_size':mo.s*mo.m,
          'source_size':mo.feedback_size,'converged':inf['converged'],'steps':inf['steps'],
          'source_seconds':inf['seconds'],'full_newton_seconds':ref['seconds'],
          'residual_independent':infnorm(mo.residual(U,X,physical=True,independent=True)),
          'difference':max(infnorm(U-Ur),infnorm(X-Xr)),
          'min_source_increment':min(h['min_source_increment'] for h in inf['history']
                                     if 'min_source_increment' in h),
          'min_source_residual':min(h['min_source_residual'] for h in inf['history']),
          'history':inf['history']})
        print(i,inf['converged'],inf['steps'],rows[-1]['residual_independent'],flush=True)
    (Path(__file__).parent/'source_newton_results.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
