"""Build scientific figures solely from saved execution results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
O=ROOT/'figures';O.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'savefig.dpi':180,'pdf.fonttype':42})
qdata=json.loads((ROOT/'results/q_sweep.json').read_text())['cases']
hp=json.loads((ROOT/'results/high_precision.json').read_text())['cases']
fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
rows=[r for r in qdata if r['q']>0 and r['q']>=1e-20]
q=np.array([r['q'] for r in rows])
for key,label,color in [('full_condition','Full Jacobian','#be4b42'),('reduced_condition','Perron-constrained Jacobian','#087e8b')]:
 axs[0].loglog(q,[r['condition'][key] for r in rows],'o-',label=label,color=color,lw=2,ms=4)
axs[0].set(xlim=(2e-2,5e-21),xlabel='Killing rate q (decreasing)',ylabel='2-norm condition number',title='A. Critical 9-state star-PH model')
axs[0].legend(loc='upper left',frameon=False)
axs[0].grid(alpha=.18,which='major')
rows=[r for r in hp if r['q']>0]
q=np.array([r['q'] for r in rows])
for key,label,color,mark in [('full_newton','Full Newton','#be4b42','o'),('fluid_embedding','Fluid embedding','#8a70aa','s'),('anchored_newton','Perron-constrained Newton','#087e8b','o')]:
 vals=[r['methods'][key].get('forward_error',np.nan) for r in rows]
 axs[1].loglog(q,vals,mark+'-',label=label,color=color,lw=2,ms=4)
axs[1].set(xlim=(2e-2,5e-29),ylim=(3e-17,1e-6),xlabel='Killing rate q (decreasing)',ylabel='Actual forward error (matrix infinity norm)',title='B. Independent 100-digit 3-state reference')
axs[1].legend(loc='center left',frameon=False)
axs[1].grid(alpha=.18,which='major')
axs[1].text(.03,.94,'Missing fluid points: recorded failure',transform=axs[1].transAxes,va='top',fontsize=8,color='#555555')
fig.savefig(O/'perron_accuracy.png');fig.savefig(O/'perron_accuracy.pdf');plt.close(fig)

c=json.loads((ROOT/'results/counterexamples.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
a=c['heavy_tail']['rows']
axs[0].semilogx([r['q'] for r in a[1:]],[r['log_slope'] for r in a[1:]],'o-',color='#087e8b',label='Measured local exponent')
axs[0].axhline(2/3,color='#087e8b',ls='--',label='Pareto prediction: 2/3')
axs[0].axhline(.5,color='#be4b42',ls=':',label='Finite-variance prediction: 1/2')
axs[0].set(xlim=(2e-6,5e-21),ylim=(.48,.69),xlabel='Killing rate q (decreasing)',ylabel='Slope of log(theta) versus log(q)',title='C. Finite jump rate does not imply a square root')
axs[0].legend(frameon=False,loc='center left',fontsize=8);axs[0].grid(alpha=.18)
a=c['small_gap']
axs[1].loglog([r['epsilon'] for r in a],[r['condition']['reduced_condition'] for r in a],'o-',color='#c17628')
axs[1].set(xlim=(2,5e-6),xlabel='Mixing-rate multiplier (decreasing)',ylabel='Reduced Jacobian condition number',title='D. One constraint does not remove all slow modes')
axs[1].grid(alpha=.18,which='major')
fig.savefig(O/'limits_and_counterexamples.png');fig.savefig(O/'limits_and_counterexamples.pdf');plt.close(fig)
print('Created figures/perron_accuracy.png and limits_and_counterexamples.png')
