"""Recreate final extension figures from archived, audited CSVs."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
r=pd.read_csv(ROOT/'benchmarks/10_selective_logits/run_01/paired_ratios.csv')
assert len(r)==180
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
colors={'fp16':'#3268a8','int8':'#b65d13'}
def save(fig,name):
    for ext in ('png','svg'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=240,bbox_inches='tight',facecolor='white')
    plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=False)
for ax,metric,title in zip(axes,['peak_allocated_bytes','ttft_ms'],['(a) Peak allocated memory reduction','(b) Time to first token reduction']):
    for p in ('fp16','int8'):
        for b,marker,ls in [(1,'o',':'),(4,'s','--'),(16,'D','-')]:
            z=r[(r.precision==p)&(r.batch_size==b)&(r.metric==metric)].sort_values('prompt_tokens')
            assert len(z)==3
            y=100*(1-z.median_selective_over_full.to_numpy())
            lo=100*(1-z.p75.to_numpy()); hi=100*(1-z.p25.to_numpy())
            ax.plot(z.prompt_tokens,y,color=colors[p],marker=marker,linestyle=ls,label=f'{p.upper()} B{b}')
            if metric=='ttft_ms':
                ax.errorbar(z.prompt_tokens,y,yerr=[y-lo,hi-y],fmt='none',ecolor=colors[p],alpha=.48,capsize=3)
    ax.axhline(0,color='.45',linewidth=.8)
    ax.set_xticks([128,256,512]);ax.set_xlabel('Prompt length (tokens)')
    ax.set_ylabel('Reduction vs. full logits (%)');ax.set_title(title,fontsize=11)
    ax.grid(axis='y',alpha=.2)
axes[0].set_ylim(-3,72)
axes[1].set_ylim(-14,32)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=6,frameon=False,bbox_to_anchor=(.5,.045))
fig.suptitle('Selective logits reduces peak memory, especially at larger batches',fontsize=14,fontweight='bold')
fig.text(.5,.012,'Median paired reduction; TTFT bars show Q1–Q3. Pairs per condition: B1=80, B4=20, B16=5.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.12,1,.92])
save(fig,'09_selective_logits')
base=ROOT/'benchmarks/11_answer_position_bias/run_01'
fig,ax=plt.subplots(figsize=(7.4,4.5))
x=np.arange(4)
for j,p in enumerate(('fp16','int8')):
    z=pd.read_csv(base/p/'accuracy_by_position.csv')
    assert z.correct_position.tolist()==list('ABCD') and (z.n==100).all()
    y=100*z.accuracy.to_numpy()
    bars=ax.bar(x+(j-.5)*.34,y,.34,label=p.upper(),color=colors[p])
    ax.bar_label(bars,fmt='%.0f%%',padding=3,fontsize=10)
ax.set_xticks(x,list('ABCD'));ax.set_ylim(0,100);ax.set_ylabel('Accuracy (%)');ax.set_xlabel('Correct answer position')
ax.set_title('Accuracy declines when the correct answer appears later',fontsize=12,fontweight='bold')
ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.text(.5,.015,'Same 100 ARC-Easy questions at each position; four cyclic rotations per question.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.06,1,1])
save(fig,'10_answer_position_accuracy')
