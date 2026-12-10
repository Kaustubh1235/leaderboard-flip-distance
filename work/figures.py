"""Generate two single-column vector figures from the saved numerical results."""
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR', tempfile.gettempdir()+'/rb-fragility-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import pandas as pd
import numpy as np
from prepare import OUT

plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':7,'xtick.labelsize':7,
                     'ytick.labelsize':7,'font.family':'DejaVu Sans','pdf.fonttype':42,
                     'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.6})
navy,red,green='#164B73','#AF4B19','#18735F'
def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DADDDD',linewidth=.5)
    ax.tick_params(length=2.5,width=.6)
    ax.set_xlim(0,1)
    ax.set_xticks(np.arange(6)/5)

def main():
    p=pd.read_csv(OUT/'pairs.csv').query("variant=='U' and top10")
    six=pd.read_csv(OUT/'rb2_six_domain_pairs.csv').query("cohort=='eligible' and rank_b<=10")
    fig,ax=plt.subplots(figsize=(3.5,2.35))
    for radii,label,color,ls in [(p[p.benchmark=='rb1'].radius,'RB1 core',navy,'-'),
                                (p[p.benchmark=='rb2'].radius,'RB2, five domains',red,'--'),
                                (six.radius,'RB2, six published domains',green,'-.')]:
        x=np.sort(radii[np.isfinite(radii)])
        y=np.arange(1,len(x)+1)/len(radii)
        ax.step(np.r_[0,x,1],np.r_[0,y,y[-1]],where='post',color=color,ls=ls,lw=1.5,label=label)
    style(ax)
    ax.set_ylim(0,1.04)
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set(xlabel='Total-variation budget',ylabel='Top-ten pairs reaching a tie')
    ax.legend(loc='lower right',frameon=True,framealpha=.97,edgecolor='none')
    fig.subplots_adjust(left=.18,bottom=.22,right=.97,top=.96)
    fig.savefig(OUT/'pair_distribution.pdf')
    plt.close(fig)
    df=pd.read_csv(OUT/'winner_curve.csv')
    fig,axes=plt.subplots(2,1,figsize=(3.5,2.9),sharex=True)
    for ax,b in zip(axes,['rb1','rb2']):
        vs=[('U','U',navy,'-'),('S','S',red,'--'),('Sec','Sec',green,'-.')] if b=='rb1' else [('U','U = Sec',navy,'-'),('S','S',red,'--')]
        for v,label,color,ls in vs:
            series=df[(df.benchmark==b)&(df.variant==v)].sort_values('radius')
            ax.step(series.radius,series['count'],where='post',label=label,c=color,ls=ls,lw=1.5)
        ax.set_ylabel(b.upper()+' co-leaders')
        ax.legend(loc='upper left',ncol=len(vs),handlelength=1.5,columnspacing=.8,frameon=False)
        style(ax)
    axes[0].set_ylim(-3,83)
    axes[0].set_yticks([1,25,50,75])
    axes[1].set_ylim(.9,2.45)
    axes[1].set_yticks([1,2])
    axes[1].set_xlabel('Total-variation budget')
    fig.subplots_adjust(left=.18,right=.97,bottom=.16,top=.97,hspace=.22)
    fig.savefig(OUT/'possible_winners.pdf')
    plt.close(fig)

if __name__=='__main__':
    main()
