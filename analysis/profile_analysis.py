"""Phase 9: reproduce figures from original profiler tables (CPU only)."""
from pathlib import Path
import re, csv
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
paths={'FP16 B1':'03_fp16_baseline','FP16 B4':'05_fp16_batching','INT8 B1':'04_int8_quantisation','INT8 B4':'06_int8_batching'}
def ms(s):
    m=re.fullmatch(r'([\d.]+)(us|ms|s)',s)
    return float(m[1])*{'us':.001,'ms':1,'s':1000}[m[2]]
def read(path):
    t=path.read_text()
    totals=[ms(re.search(r'Self '+k+r' time total:\s*(\S+)',t)[1]) for k in ['CPU','CUDA']]
    ops={}
    for line in t.splitlines():
        a=line.split()
        if a and a[0].startswith(('aten::','bitsandbytes::')):
            ops[a[0]]=(ms(a[6]),int(a[-1]))
    return totals,ops
data={k:read(ROOT/'benchmarks'/p/'run_01'/'profiler_table.txt') for k,p in paths.items()}
with (ROOT/'analysis'/'profiling_summary.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['condition','self_cpu_ms','self_cuda_ms'])
    for k,(tot,_) in data.items():w.writerow([k,*tot])
with (ROOT/'analysis'/'profiling_operators.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['condition','operator','self_cuda_ms','calls'])
    for k,(_,ops) in data.items():
        for op,(time,calls) in ops.items():w.writerow([k,op,time,calls])
def save(fig,name):
    for ext in ['png','svg']:fig.savefig(OUT/(name+'.'+ext),dpi=220,bbox_inches='tight')
    plt.close(fig)
fig,ax=plt.subplots(figsize=(7.5,4.6))
ops=list(data['FP16 B1'][1].items())[:6]
ax.barh([o[0].replace('aten::','').replace('_efficient_attention_forward','efficient attention') for o in ops],[o[1][0] for o in ops])
ax.invert_yaxis();ax.set_xlabel('Self CUDA time (ms)');ax.set_title('FP16 baseline: matrix multiplication dominates recorded GPU time')
fig.tight_layout();save(fig,'07_baseline_profile')
fig,ax=plt.subplots(figsize=(7.5,4.6))
x=list(range(4));ax.bar([i-.18 for i in x],[data[k][0][0] for k in data],.36,label='Self CPU')
ax.bar([i+.18 for i in x],[data[k][0][1] for k in data],.36,label='Self CUDA')
ax.set_xticks(x,list(data));ax.set_ylabel('Reported time (ms)');ax.legend();ax.set_title('INT8 has higher recorded CPU and GPU operator costs')
fig.tight_layout();save(fig,'08_profile_comparison')
