"""Generate report figures from committed Phase 7 summaries. CPU only."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'benchmarks/07_scaling/run_02/timed_attempts/attempt_01'
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
s=pd.read_csv(SRC/'scaling_summary.csv')
q=pd.read_csv(SRC/'quality_summary.csv')
assert len(s)==270 and len(q)==10
def get(p,m,l=256):
    return s[(s.precision==p)&(s.metric==m)&(s.prompt_tokens==l)].sort_values('batch_size')
def save(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/(name+'.png'),dpi=220,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)
def line(m,y,name,scale=1,iqr=False):
    fig,ax=plt.subplots(figsize=(7,4))
    for p in ['fp16','int8']:
        d=get(p,m)
        x=d.batch_size.to_numpy()
        yv=d['median'].to_numpy()/scale
        ax.plot(x,yv,marker='o',label=p.upper())
        if iqr: ax.fill_between(x,d.p25.to_numpy()/scale,d.p75.to_numpy()/scale,alpha=.18)
    ax.set(xlabel='Batch size',ylabel=y,xticks=[1,2,4,8,16],ylim=(0,None))
    ax.legend();ax.grid(alpha=.2)
    save(fig,name)
line('decode_tokens_s','Aggregate decode throughput (tokens/s)','01_decode_scaling',iqr=True)
line('latency_ms','Median request latency (s)','02_latency_scaling',1000,True)
line('peak_allocated_bytes','Peak allocated GPU memory (MiB)','03_memory_scaling',1048576)
fig,ax=plt.subplots(figsize=(7,4))
for length in [128,256,512]:
    d=get('fp16','ttft_ms',length)
    ax.plot(d.batch_size,d['median'],marker='o',label=f'{length} input tokens')
ax.set(xlabel='Batch size',ylabel='TTFT (ms)',xticks=[1,2,4,8,16],ylim=(0,None));ax.legend();ax.grid(alpha=.2)
save(fig,'04_prefill_ttft')
fig,ax=plt.subplots(figsize=(7,4))
for p in ['fp16','int8']:
    d=q[q.precision==p].sort_values('batch_size')
    ax.plot(d.batch_size,100*d.accuracy,marker='o',label=p.upper())
ax.set(xlabel='Batch size',ylabel='ARC-Easy subset accuracy (%)',xticks=[1,2,4,8,16],ylim=(0,100));ax.legend();ax.grid(alpha=.2)
save(fig,'05_quality')
fig,ax=plt.subplots(figsize=(7,4))
for p in ['fp16','int8']:
    x=get(p,'peak_allocated_bytes')['median'].to_numpy()/1048576
    d=get(p,'decode_tokens_s')
    y=d['median'].to_numpy()
    ax.plot(x,y,marker='o',label=p.upper())
    for a,b,c in zip(x,y,d.batch_size): ax.annotate(f'B{c}',(a,b),xytext=(5,5),textcoords='offset points',fontsize=8)
ax.set(xlabel='Peak allocated GPU memory (MiB)',ylabel='Aggregate decode throughput (tokens/s)',ylim=(0,None));ax.legend();ax.grid(alpha=.2)
save(fig,'06_memory_throughput_tradeoff')
print('Saved six figures in PNG and SVG:',OUT)
