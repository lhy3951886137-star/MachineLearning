"""Standalone scientific figures for the completed evaluation and training history."""
from pathlib import Path
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent


def interval(rate):
    n=100;z=1.959963984540054;den=1+z*z/n
    center=(rate+z*z/(2*n))/den
    radius=z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/den
    return center-radius,center+radius


def main():
    data=json.loads((ROOT/'results/comparison_summary.json').read_text(encoding='utf-8'))
    previous=data['previous'];current=data['new_RNRDP']
    values=[previous['official_PPO_pose_original'],previous['ACT_UACT_proposal_C0'],previous['RAIN_original'],current]
    names=['PPO\nstandard','U-ACT\nproposal C0','RAIN\nreleased','RNR-DP\nlocally trained']
    colors=['#3975a5','#8d96a0','#db8d3c','#6d59a3']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
    for ax,key,title in zip(axes,['success_rate','collision_rate'],['Collision-free task success','Obstacle collision']):
        rates=np.asarray([v[key] for v in values]);bounds=np.asarray([interval(r) for r in rates])
        errors=np.stack([rates-bounds[:,0],bounds[:,1]-rates])*100
        ax.bar(np.arange(4),rates*100,color=colors,width=.65,yerr=errors,capsize=4,
               error_kw={'elinewidth':1,'capthick':1},zorder=3)
        ax.set_xticks(np.arange(4),names);ax.set_title(title);ax.set_ylim(0,100)
        ax.grid(axis='y',alpha=.25,zorder=0)
        for i,rate in enumerate(rates):ax.text(i,rate*100+errors[1,i]+2,f'{rate:.0%}',ha='center',fontsize=10)
    axes[0].set_ylabel('Episodes (%)')
    fig.suptitle('3D PushT with three randomized 4 cm cube obstacles',fontsize=13)
    fig.text(.5,.025,'100 identical layouts per model; Wilson 95% intervals. Training data/budgets differ across models.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.08,1,.94))
    folder=ROOT/'figures';folder.mkdir(exist_ok=True)
    for suffix in ['png','svg']:fig.savefig(folder/f'paired_obstacle_evaluation.{suffix}',bbox_inches='tight')
    plt.close(fig)
    metrics=[json.loads(line) for line in (ROOT/'logs/training_metrics.jsonl').read_text().splitlines() if line.strip()]
    validations=json.loads((ROOT/'validation_summary.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot([x['iteration'] for x in metrics],[x['mean_recent_loss'] for x in metrics],color='#6d59a3',linewidth=1)
    axes[0].set(xlabel='Optimizer updates',ylabel='Mean recent denoising MSE',yscale='log',title='Training loss')
    rows=validations['rows']
    axes[1].plot([x['iteration'] for x in rows],[100*x['success_rate'] for x in rows],'o-',color='#3975a5')
    axes[1].axvline(validations['best_iteration'],linestyle='--',color='#db8d3c',label='Selected checkpoint')
    axes[1].set(xlabel='Optimizer updates',ylabel='Native validation success (%)',ylim=(0,100),title='Independent native PushT validation')
    axes[1].legend(frameon=False)
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout()
    for suffix in ['png','svg']:fig.savefig(folder/f'rnrdp_training_history.{suffix}',bbox_inches='tight')
    plt.close(fig)
    print('Created standalone PNG and SVG figures.')


if __name__=='__main__':main()
