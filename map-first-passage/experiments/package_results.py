"""Create the executed example notebook and a complete reproducible archive."""
from pathlib import Path
import argparse, json, csv, io, contextlib, hashlib, zipfile, uuid, base64, os

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output'


def build_notebook():
    notes=[
      ('markdown', '# MAP算法改进：可运行小型复现\n\n本Notebook与同目录的experiments、analysis、output配套。所有代码格已通过Python实际执行，stdout和图像保留。正式计时采用JSON中的重复样本；本页新跑的小例仅作交互复现。'),
      ('code', '''import os, sys, json
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
ROOT=Path.cwd()
if not (ROOT/'experiments').is_dir() and (ROOT.parent/'experiments').is_dir():
    ROOT=ROOT.parent
assert (ROOT/'experiments').is_dir(), '请先完整解压研究包'
sys.path.insert(0,str(ROOT/'experiments'))
import numpy as np
import scipy
from map_solvers import make_model, fixed_point, fluid_embedding, newton_krylov, infnorm
print('NumPy',np.__version__,'SciPy',scipy.__version__)
'''),
      ('markdown', '## 1. 重新求解一个15状态模型\n\n秒数是本格的一次运行；两个ADDA热启动计入Newton时间。残差另用原PH Sylvester公式验证。'),
      ('code', '''mo=make_model(3,15)
for name,solver in [
    ('Algorithm2 shared',lambda:fixed_point(mo)),
    ('fluid embedding',lambda:fluid_embedding(mo)),
    ('structured Newton',lambda:newton_krylov(mo))]:
    U,X,info=solver()
    print(name, 'seconds=',round(info['seconds'],6),
          'independent residual=',infnorm(mo.residual(U,X,method='syl')))
'''),
      ('markdown','## 2. 正式重复计时的75状态结果\n\n相同共享核下比较，区分核优化与外层Newton收益。'),
      ('code', '''paper=json.loads((ROOT/'output/results/paper.json').read_text())
rows={r['method']:r for r in paper['rows'] if r['s']==75}
for key,r in rows.items():
    print(key, r['seconds_median'], r['residual_independent'])
print('Speedup vs shared-kernel Algorithm2 =',
      rows['algorithm2_shared_phi']['seconds_median']/rows['newton_preconditioned']['seconds_median'])
'''),
      ('markdown','## 3. 临界模型不能只看残差\n\n标量真解为0；下面数据来自相邻差停止规则的816,498次实际更新。'),
      ('code', '''scalar=json.loads((ROOT/'analysis/critical_scalar_results.json').read_text())
print(json.dumps(scalar['paper_stopping_rule'],indent=2))
mixed=json.loads((ROOT/'analysis/critical_mixed_results.json').read_text())
print('Full Jacobian min singular value:',mixed['full_J_singular_values'][-1])
print('Reduced Jacobian min singular value:',mixed['reduced_J_singular_values'][-1])
print('Constrained Newton vs 80-digit reference:',mixed['reduced_newton_history'][-1])
'''),
      ('markdown','## 4. 实际运行临界守恒修正\n\n先在q=0.001求近解，再对目标q=0施加精确守恒参数化并重新求解原方程。'),
      ('code', '''regular=make_model(3,9,q=.001,lam=1/3,conservative=True)
Uq,Xq,seed=newton_krylov(regular)
critical=make_model(3,9,q=0,lam=1/3,conservative=True)
Uc,Xc,refine=newton_krylov(critical,constrained=True,initial=(Uq,Xq))
print('Seed updates',seed['newton_steps'],'constrained updates',refine['newton_steps'])
print('Independent original residual',infnorm(critical.residual(Uc,Xc,method='syl')))
print('X row-sum deviation',np.max(np.abs(Xc.sum(1))))
print('U row-sum deviation',np.max(np.abs(Uc.sum(1)-1)))
'''),
      ('markdown','## 5. 从保存的实际迭代轨迹画图'),
      ('code', '''import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(7,4))
curves=paper['details']['ex3_s75_printed_star']['curves']
for key,label in [('algorithm2_shared_phi','Algorithm 2, shared kernel'),
                  ('newton_preconditioned','Structured Newton')]:
    hist=curves[key]
    ax.semilogy([v['iteration'] for v in hist],[v['residual'] for v in hist],'.-',label=label)
ax.axhline(1e-12,color='gray',linestyle=':')
ax.set(xlabel='Updates',ylabel='Original residual',title='Measured convergence, s = 75')
ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
''')
    ]
    cells=[];namespace={};counter=0
    for kind,src in notes:
        cell={'cell_type':kind,'id':uuid.uuid4().hex[:8],'metadata':{},'source':src.splitlines(keepends=True)}
        if kind=='code':
            counter+=1
            captured=io.StringIO()
            with contextlib.redirect_stdout(captured):
                exec(compile(src,'notebook_cell_'+str(counter),'exec'),namespace)
            outputs=[]
            if captured.getvalue():
                outputs.append({'output_type':'stream','name':'stdout','text':captured.getvalue().splitlines(keepends=True)})
            if 'fig,ax=plt.subplots' in src:
                mem=io.BytesIO();namespace['fig'].savefig(mem,format='png',dpi=140)
                outputs.append({'output_type':'display_data','metadata':{},'data':{
                  'image/png':base64.b64encode(mem.getvalue()).decode(),
                  'text/plain':['Measured convergence plot']}})
                namespace['plt'].close(namespace['fig'])
            cell.update(execution_count=counter,outputs=outputs)
        cells.append(cell)
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
              'language_info':{'name':'python','version':'3.12.16'},
              'execution_note':'Each code cell executed sequentially in a persistent Python namespace; outputs captured from actual execution.'},
              'nbformat':4,'nbformat_minor':5}
    path=ROOT/'Reproduce_MAP_Study.ipynb'
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=2))
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-notebook',action='store_true',
                        help='Reuse saved executed notebook outputs without running the cells again.')
    args=parser.parse_args()
    if args.reuse_notebook:
        nb=next((p for p in (ROOT/'Reproduce_MAP_Study.ipynb',OUT/'Reproduce_MAP_Study.ipynb')
                 if p.is_file()),None)
        if nb is None:
            parser.error('--reuse-notebook requires an existing Reproduce_MAP_Study.ipynb')
    else:
        nb=build_notebook()
    attached=ROOT/'upload/s10915-025-02892-3.pdf'
    if attached.is_file():
        source_hash=hashlib.sha256(attached.read_bytes()).hexdigest()
    else:
        source_hash=None
        for saved in (ROOT/'MANIFEST_SHA256.json',OUT/'MANIFEST_SHA256.json'):
            if saved.is_file():
                previous=json.loads(saved.read_text())
                if previous.get('source_paper_doi')=='10.1007/s10915-025-02892-3':
                    source_hash=previous.get('source_paper_sha256')
                    if source_hash:
                        break
        if not source_hash:
            parser.error('Original paper is absent and no existing manifest supplies its SHA-256.')
    rows=[]
    for suite in ['paper','nearcritical','nonph','random','ablation']:
        for r in json.loads((OUT/'results'/f'{suite}.json').read_text())['rows']:
            rows.append({'suite':suite,**r})
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/'All_Main_Comparisons.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    files=[]
    for folder in ['experiments','analysis']:
        files += [p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ['.py','.md','.json']]
    # Include the follow-up study; source-paper copies and temporary renders stay local.
    research=ROOT/'research'
    if research.is_dir():
        excluded={'paper.txt','paper_p15.png','paper_p21.png','paper_p23.png','paper_p25.png'}
        suffixes={'.py','.md','.json','.csv','.npz','.png','.pdf','.log'}
        files += [p for p in research.rglob('*') if p.is_file()
                  and '__pycache__' not in p.parts and p.suffix in suffixes
                  and p.name not in excluded]
    files += [ROOT/'README.md',ROOT/'requirements.txt']
    files += [p for p in (ROOT/'.gitignore',) if p.is_file()]
    files += [p for p in OUT.rglob('*') if p.is_file() and p.suffix in ['.md','.csv','.json','.npz','.png','.pdf','.log']]
    # Avoid adding manifest to itself, or any previous archive/notebook duplicate.
    files=sorted({p for p in files if p.name!='MANIFEST_SHA256.json'})
    entries={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    entries['Reproduce_MAP_Study.ipynb']=hashlib.sha256(nb.read_bytes()).hexdigest()
    manifest={'sha256':entries,'source_paper_doi':'10.1007/s10915-025-02892-3',
              'source_paper_sha256':source_hash,
              'source_paper_included':False}
    manifest_path=OUT/'MANIFEST_SHA256.json'
    manifest_path.write_text(json.dumps(manifest,indent=2))
    (ROOT/'MANIFEST_SHA256.json').write_text(manifest_path.read_text())
    archive=OUT/'MAP_Reproducible_Research.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files:
            z.write(p,str(p.relative_to(ROOT)))
        z.write(nb,'Reproduce_MAP_Study.ipynb')
        z.write(manifest_path,'MANIFEST_SHA256.json')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        archived=set(z.namelist())
        for p,digest in entries.items():
            assert p in archived,p
            assert hashlib.sha256(z.read(p)).hexdigest()==digest,p
    print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,
                      'files':len(archived),'main_comparisons':len(rows),
                      'notebook_executed':not args.reuse_notebook,
                      'notebook_outputs_reused':args.reuse_notebook},indent=2))


if __name__=='__main__':
    main()
