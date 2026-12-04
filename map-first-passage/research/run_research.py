"""Run the saved MAP research project without network or automatic installation.

From the extracted project root:
  python research/run_research.py --quick
  python research/run_research.py --all
"""
from pathlib import Path
import argparse, os, subprocess, sys, time
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--quick',action='store_true')
    g.add_argument('--all',action='store_true')
    a=p.parse_args()
    env=os.environ.copy()
    for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
        env[key]='1'
    tasks=[]
    if a.all:
        tasks += [['research/audit/independent_audit.py'],['research/audit/perron_audit.py']]
    tasks += [['research/src/run_anchor_experiments.py']+(['precision','sweep','regimes','random'] if a.all else ['precision','sweep']),
              ['research/src/counterexamples.py'],['research/spectral/explore_spectral.py']]
    if a.all:
        tasks += [['research/frontier/run_frontier.py'],['research/frontier/run_source.py'],
                  ['research/frontier/rational_certificate.py']]
    tasks += [['research/frontier/verify_certificates.py'],['research/src/build_figures.py'],['research/src/build_report.py']]
    started=time.perf_counter()
    for task in tasks:
        print('\nRunning: '+' '.join(task),flush=True)
        subprocess.run([sys.executable,*task],cwd=ROOT,env=env,check=True)
    print(f'\nCompleted {len(tasks)} stages in {time.perf_counter()-started:.2f} seconds.',flush=True)
if __name__=='__main__':main()
