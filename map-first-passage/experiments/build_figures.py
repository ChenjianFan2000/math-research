"""Build publication-style figures directly from the measured JSON files."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output/figures'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.grid':True,'grid.alpha':.2,'figure.dpi':150})
colors = {'algorithm2_syl':'#9ca3af','algorithm2_cached_schur':'#9b69b4',
          'algorithm2_shared_phi':'#177e89','fluid_embedding':'#cf7c24',
          'newton_preconditioned':'#2146a7'}
labels = {'algorithm2_syl':'Alg. 2: individual Sylvester',
          'algorithm2_cached_schur':'Alg. 2: reused Schur',
          'algorithm2_shared_phi':'Alg. 2: exact shared kernel',
          'fluid_embedding':'Fluid embedding + ADDA',
          'newton_preconditioned':'Structured Newton-Krylov'}


def load(name):
    return json.loads((ROOT/'output/results'/f'{name}.json').read_text())


def main():
    data=load('paper')
    fig, axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for meth in labels:
        rows=[r for r in data['rows'] if r['method']==meth]
        axs[0].plot([r['s'] for r in rows],[r['seconds_median'] for r in rows],
                    'o-',color=colors[meth],label=labels[meth],linewidth=1.8,markersize=4)
    axs[0].set(yscale='log',xlabel='Original states s',ylabel='Wall time (seconds, log scale)',
               title='A. Example 3: five-run medians',xticks=[15,30,45,60,75])
    axs[0].legend(fontsize=8,frameon=False,loc='upper left')
    curves=data['details']['ex3_s75_printed_star']['curves']
    for meth in ['algorithm2_shared_phi','newton_preconditioned']:
        h=curves[meth]
        axs[1].plot([v['iteration'] for v in h],[v['residual'] for v in h],
                    'o-',markersize=3,color=colors[meth],label=labels[meth])
    axs[1].set(yscale='log',xlabel='Outer / Newton updates',ylabel='Original-equation residual (infinity norm)',
               title='B. Example 3: s = 75')
    axs[1].axhline(1e-12,color='#64748b',ls=':',label='Stopping target')
    axs[1].legend(fontsize=8,frameon=False,loc='upper right')
    fig.suptitle('Exact jump elimination and a structured Newton correction',fontsize=14,fontweight='bold')
    fig.savefig(OUT/'performance.png',dpi=200)
    fig.savefig(OUT/'performance.pdf')
    plt.close(fig)

    scalar=json.loads((ROOT/'analysis/critical_scalar_results.json').read_text())
    mixed=json.loads((ROOT/'analysis/critical_mixed_results.json').read_text())
    fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    h=scalar['samples']+[dict(iteration=scalar['paper_stopping_rule']['iterations'],
         forward_error=scalar['paper_stopping_rule']['forward_error'],
         residual=scalar['paper_stopping_rule']['residual'])]
    k=np.array([v['iteration'] for v in h])
    axs[0].loglog(k,[v['forward_error'] for v in h],'o-',color='#b64533',label='True solution error')
    axs[0].loglog(k,[v['residual'] for v in h],'s-',color='#177e89',label='Equation residual')
    axs[0].loglog(k,2/(3*k),'--',color='#9b69b4',label='Asymptotic error 2/(3k)')
    axs[0].axhline(1e-12,color='#64748b',ls=':')
    axs[0].set(xlabel='Fixed-point updates (log scale)',ylabel='Error / residual (log scale)',
               title='A. Critical scalar model: residual is not error')
    axs[0].legend(frameon=False,fontsize=8)
    h=mixed['reduced_newton_history']
    axs[1].semilogy([v['iteration'] for v in h],[v['residual_inf'] for v in h],'o-',
                    color='#2146a7',label='Reduced-equation residual')
    axs[1].semilogy([v['iteration'] for v in h],[v['forward_error_inf'] for v in h],'s-',
                    color='#b64533',label='Error vs 80-digit reference')
    axs[1].set(xlabel='Constrained Newton updates',ylabel='Error / residual (log scale)',
               title='B. Mixed critical model: conservation removes singularity',xticks=range(5))
    axs[1].legend(frameon=False,fontsize=8)
    fig.suptitle('Critical drift needs the known probability constraints',fontsize=14,fontweight='bold')
    fig.savefig(OUT/'critical_accuracy.png',dpi=200)
    fig.savefig(OUT/'critical_accuracy.pdf')
    plt.close(fig)

    data=load('nearcritical')
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    for meth in ['algorithm2_shared_phi','fluid_embedding','newton_preconditioned']:
        rows=[r for r in data['rows'] if r['method']==meth]
        ax.loglog([r['q'] for r in rows],[r['seconds_median'] for r in rows],
                   'o-',color=colors[meth],label=labels[meth])
    ax.invert_xaxis()
    ax.set(xlabel='Killing rate q (decreasing toward criticality)',ylabel='Wall time (seconds)',
           title='Conservative s = 15 model, zero underlying mean drift')
    ax.legend(frameon=False,fontsize=9)
    fig.savefig(OUT/'nearcritical_tradeoff.png',dpi=200)
    fig.savefig(OUT/'nearcritical_tradeoff.pdf')
    plt.close(fig)
    print('Saved figures to',OUT)


if __name__ == '__main__':
    main()
