from pathlib import Path
import io, re, json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/pdf'; OUT.mkdir(parents=True,exist_ok=True)
PDF=OUT/'YZM513_Project2_Final_Report.pdf'
s=pd.read_csv(ROOT/'analysis/scaling_comparison.csv')
q=pd.read_csv(ROOT/'benchmarks/07_scaling/run_02/timed_attempts/attempt_01/quality_summary.csv')
p10=ROOT/'benchmarks/10_selective_logits/run_01'
r=pd.read_csv(p10/'paired_ratios.csv'); ps=pd.read_csv(p10/'performance_summary.csv'); c=pd.read_csv(p10/'correctness_summary.csv')
assert len(s)==30 and len(q)==10 and len(r)==180 and len(ps)==360 and len(c)==18
assert c.matching_tokens.sum()==c.total_tokens.sum()==8064
phases=['03_fp16_baseline','04_int8_quantisation','05_fp16_batching','06_int8_batching']
labels=['FP16 B1','INT8 B1','FP16 B4','INT8 B4']
def path(p,f): return ROOT/'benchmarks'/p/'run_01'/f
def ms(v):
    m=re.fullmatch(r'([\d.]+)(us|ms|s)',v); return float(m[1])*{'us':.001,'ms':1,'s':1000}[m[2]]
prof=[path(p,'profiler_table.txt').read_text() for p in phases]
selfcuda=[ms(re.search(r'Self CUDA time total:\s*(\S+)',t)[1]) for t in prof]
selfcpu=[ms(re.search(r'Self CPU time total:\s*(\S+)',t)[1]) for t in prof]
util=[pd.read_csv(path(p,'gpu_utilization.csv')) for p in phases]
activity=[u.iloc[:,1].str.replace('%','',regex=False).astype(float) for u in util]
main=s.query('prompt_tokens==256').set_index(['precision','batch_size'])
keys=[('fp16',1),('int8',1),('fp16',4),('int8',4)]
rows=main.loc[keys]
C=['#235580','#cc7537']; navy='#18334e'; muted='#556777'; gray='#e6edf2'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#243848','xtick.color':'#243848','ytick.color':'#243848','axes.grid':True,'grid.alpha':.18,'figure.dpi':180})

def finish(fig):
    buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=220,bbox_inches='tight',pad_inches=.05); plt.close(fig);buf.seek(0);return buf

def fig1():
    ops=['aten::mm','aten::_efficient_attention_forward','aten::mul','aten::addmm','aten::cat','aten::copy_']
    v=[ms(next(line.split()[6] for line in prof[0].splitlines() if line.split() and line.split()[0]==op)) for op in ops]
    f,a=plt.subplots(figsize=(6.5,2.0)); a.barh(['Matrix multiplication','Efficient attention','Elementwise multiply','Add + matrix multiply','Concatenate','Copy'][::-1],v[::-1],color=C[0]); a.set_xlabel('Reported self CUDA time (ms)');a.grid(axis='y',visible=False);a.set_xlim(0,90)
    for i,x in enumerate(v[::-1]):a.text(x+1,i,f'{x:.1f}',va='center',fontsize=8)
    return finish(f)
def fig2():
    f,ax=plt.subplots(1,2,figsize=(6.7,2.25)); x=np.arange(4); cols=[C[0],C[1],C[0],C[1]]
    for a,m,lo,hi,lab,sc in [(ax[0],'decode_tokens_s','decode_p25','decode_p75','Decode throughput (tok/s)',1),(ax[1],'latency_ms','latency_p25_ms','latency_p75_ms','Request latency (s)',1000)]:
        y=rows[m].to_numpy()/sc; err=np.array([y-rows[lo].to_numpy()/sc,rows[hi].to_numpy()/sc-y]);a.bar(x,y,color=cols,yerr=err,capsize=3,error_kw={'lw':1});a.set_xticks(x,labels,rotation=24,ha='right');a.set_ylabel(lab);a.set_ylim(0,max(y+err[1])*1.19);a.grid(axis='x',visible=False)
        for i,val in enumerate(y):a.text(i,val+err[1,i]+max(y)*.025,f'{val:.2f}',ha='center',fontsize=8)
    f.tight_layout();return finish(f)
def fig3():
    f,a=plt.subplots(figsize=(6.5,2.25));
    for j,p in enumerate(['fp16','int8']):
        d=main.loc[p].sort_index();a.plot(d.peak_allocated_mib,d.decode_tokens_s,marker='o',color=C[j],label=p.upper());
        for b,row in d.iterrows():a.annotate(f'B{b}',(row.peak_allocated_mib,row.decode_tokens_s),xytext=(4,5),textcoords='offset points',fontsize=8)
    a.set(xlabel='Peak allocated GPU memory (MiB)',ylabel='Aggregate decode (tok/s)',xlim=(550,2450),ylim=(0,650));a.legend(loc='upper left',frameon=False);f.tight_layout();return finish(f)
def fig4():
    f,ax=plt.subplots(1,2,figsize=(6.7,2.45));
    for j,p in enumerate(['fp16','int8']):
        d=main.loc[p].sort_index();b=d.index.to_numpy();ax[0].plot(b,d.decode_tokens_s,marker='o',color=C[j],label=p.upper());ax[0].fill_between(b,d.decode_p25,d.decode_p75,color=C[j],alpha=.16)
    for length,col in zip([128,256,512],['#5b9a91',C[0],C[1]]):
        d=s.query('precision=="fp16" and prompt_tokens==@length').sort_values('batch_size');ax[1].plot(d.batch_size,d.ttft_ms,marker='o',label=f'{length} prompt tokens',color=col)
    for a,y in zip(ax,['Aggregate decode (tok/s)','FP16 TTFT (ms)']):a.set(xlabel='Batch size',ylabel=y,xticks=[1,2,4,8,16],ylim=(0,None));a.legend(frameon=False,fontsize=8)
    f.tight_layout();return finish(f)
def fig5():
    f,ax=plt.subplots(1,2,figsize=(6.7,2.2),sharey=False);x=np.arange(3)
    for a,m,title in [(ax[0],'peak_allocated_bytes','Memory reduction (%)'),(ax[1],'ttft_ms','TTFT reduction (%)')]:
        for j,p in enumerate(['fp16','int8']):
            d=r.query('precision==@p and batch_size==16 and metric==@m').sort_values('prompt_tokens');v=100*(1-d.median_selective_over_full.to_numpy());err=np.array([v-100*(1-d.p75.to_numpy()),100*(1-d.p25.to_numpy())-v]);a.bar(x+(j-.5)*.36,v,.36,color=C[j],label=p.upper(),yerr=np.maximum(err,0),capsize=2,error_kw={'lw':.8})
        a.axhline(0,color='#777777',lw=.7);a.set_xticks(x,[128,256,512]);a.set_xlabel('Prompt tokens (B16)');a.set_ylabel(title);a.grid(axis='x',visible=False);a.legend(frameon=False,fontsize=8)
    f.tight_layout();return finish(f)

fontdir=Path('/usr/share/fonts/truetype/dejavu')
for name,f in [('DV','DejaVuSerif.ttf'),('DV-B','DejaVuSerif-Bold.ttf'),('DV-I','DejaVuSerif-Italic.ttf'),('DS','DejaVuSans.ttf'),('DS-B','DejaVuSans-Bold.ttf')]:pdfmetrics.registerFont(TTFont(name,str(fontdir/f)))
pdfmetrics.registerFontFamily('DV',normal='DV',bold='DV-B',italic='DV-I',boldItalic='DV-B')
styles={
 'body':ParagraphStyle('body',fontName='DV',fontSize=10.3,leading=14.3,spaceAfter=6,textColor=colors.HexColor('#242c32')),
 'h':ParagraphStyle('h',fontName='DS-B',fontSize=15,leading=18,spaceBefore=9,spaceAfter=8,textColor=colors.HexColor(navy)),
 'sub':ParagraphStyle('sub',fontName='DS-B',fontSize=11,leading=14,spaceBefore=6,spaceAfter=5,textColor=colors.HexColor(navy)),
 'title':ParagraphStyle('title',fontName='DS-B',fontSize=24,leading=29,spaceAfter=8,textColor=colors.HexColor(navy)),
 'meta':ParagraphStyle('meta',fontName='DS',fontSize=10,leading=14,spaceAfter=9,textColor=colors.HexColor(muted)),
 'caption':ParagraphStyle('caption',fontName='DV',fontSize=9,leading=12,spaceBefore=4,spaceAfter=9,textColor=colors.HexColor('#354653')),
 'small':ParagraphStyle('small',fontName='DV',fontSize=9,leading=12,spaceAfter=6,textColor=colors.HexColor('#354653')),
}
story=[]; W=A4[0]-88

def p(txt,style='body'):story.append(Paragraph(txt,styles[style]))
def h(txt):p(txt,'h')
def sub(txt):p(txt,'sub')
def page():story.append(PageBreak())
def table(data,widths=None):
    from xml.sax.saxutils import escape
    cells=[]
    for i,row in enumerate(data):
        cells.append([Paragraph(escape(str(v)),ParagraphStyle('cell',fontName='DS-B' if i==0 else 'DS',fontSize=8.2,leading=11,textColor=colors.white if i==0 else colors.HexColor('#243848'))) for v in row])
    t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(navy)),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f1f5f8'),colors.white]),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor(navy)),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#bac8d4')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6)]));story.append(t);story.append(Spacer(1,6))
def figure(buf,caption,maxh=155):
    im=Image(buf); w,h=im.imageWidth,im.imageHeight; ratio=min(W/w,maxh/h);im.drawWidth=w*ratio;im.drawHeight=h*ratio;story.append(KeepTogether([im,Paragraph(caption,styles['caption'])]))

# Page 1
p('Hardware-Aware LLM Inference Optimization','title')
p('YZM 513 Project 2 | Track B: Optimising Inference<br/>Osman Eren Turğut | Istanbul Medeniyet University | Fall 2026','meta')
h('1. Introduction')
p('A language model can produce the same answer at very different inference costs depending on numerical precision, batch size and the tensors materialised during execution. On a fixed GPU, the relevant objective is not simply to maximise a benchmark score: it is to balance response time, aggregate capacity, memory use and answer quality. In particular, reducing model-weight precision may lower memory requirements without improving speed if additional processing outweighs the gains.')
p('<b>Research question.</b> How do INT8 weight quantization and static batching affect inference latency, throughput, GPU memory usage and answer accuracy of Qwen2.5-0.5B-Instruct on a Colab NVIDIA T4? We benchmark these interventions individually and jointly, then examine scaling, profile operator activity and test a complementary selective-logits optimisation. The primary comparison is the completed same-session scaling experiment, rather than a mixture of separate Colab runs.')
p('<b>Principal findings.</b> At 256 input tokens, INT8 B1 reduces peak allocated GPU memory by 33.1% but raises median latency to 4.95 times the FP16 baseline. FP16 B4 achieves 3.93 times aggregate decode throughput with only 2.9% higher median latency. Selective logits reduce peak memory most strongly at large batches and long prompts; their timing effect depends on configuration. These results show why hardware-specific measurement is necessary.')
h('2. System and workload')
p('We used Qwen/Qwen2.5-0.5B-Instruct [1] in eager inference mode with Hugging Face Transformers and bitsandbytes. The free Colab runtime reported Tesla T4 and 15,360 MiB of GPU memory. The hardware and library version records were saved before the experiment; only the matching T4 configurations are compared.')
p('<b>Table 1.</b> Recorded environment and workload.','caption')
table([['Item','Recorded environment / experimental workload'],['Model','Qwen2.5-0.5B-Instruct; frozen model revision (Appendix A)'],['Hardware','NVIDIA Tesla T4, Turing; 15,360 MiB reported'],['Software','Python 3.13.16 at setup; CUDA 13.0; torch 2.14.1+cu130; transformers 5.24.1; bitsandbytes 0.50.2'],['Performance','128, 256, 512 input tokens; 64 generated tokens; synthetic fixed-length inputs; 32 per length in initial runs, 16 per length in scaling'],['Quality','100 held-out four-choice ARC-Easy questions [2]; fixed sample, seed 42; separate restricted A-D score']], [105,W-105])
p('Synthetic inputs isolate length-related performance from answer content, while ARC-Easy measures task-specific correctness. Their results address different questions and are not merged into a single workload. Exact dependency versions and revision identifiers are listed in the repository.','small')
page()
# Page 2
h('3. Baseline and method')
p('The baseline is FP16, batch size (B) 1, with greedy decoding and the key-value (KV) cache enabled. The four core conditions change weight precision and static batch size in a factorial comparison; all other settings are held fixed. INT8 uses BitsAndBytesConfig(load_in_8bit=True), not an all-INT8 execution path. Batching groups equal-length inputs for synchronous processing. It requires more working memory but may reuse weights and amortise operator launches across requests.')
p('<b>Table 2.</b> Original controlled design.','caption')
table([['Condition','Weight precision','Static batch'],['Baseline','FP16','1'],['Quantization','INT8','1'],['Batching','FP16','4'],['Combined','INT8','4']], [W*.40,W*.32,W*.28])
p('The initial experiments (Phases 3–6) used all 32 prompts per length and separate Colab sessions. The final matched scaling run (Phase 7, run_02/attempt_01) used the first 16 saved prompts at each length, both precisions and batch sizes 1, 2, 4, 8 and 16 in one T4 session, FP16 followed by INT8; one model was resident at a time. Three warm-up batches preceded five passes over the inputs for each condition. This yields 30 conditions, 930 timed batch records and 2,400 request evaluations. The partial run_01 is excluded.')
sub('Timing, memory and correctness')
p('Inputs were GPU-resident. The shared benchmark uses torch.cuda.synchronize() before timing, after first-token selection and after generation, then reads time.perf_counter(). For B requests, L prompt tokens and N=64 outputs, TTFT is the first interval (prefill plus first-token selection); TPOT is decode time/(N-1); aggregate prefill throughput is B×L/TTFT; decode throughput is B×(N-1)/decode time; total output throughput is B×N/latency. The full request latency is shared by each member of a ready batch. The benchmark resets CUDA peak-memory statistics and records max_memory_allocated and max_memory_reserved. Medians, interquartile ranges (IQRs) and request p95 are reported; diagnostics are separate from timed runs.')
p('Quality is scored independently using the maximum next-token logit of single-token A-D variants (with and without a leading space); the selected label is compared with the reference answer. Batched scoring uses padding, masks and explicit position IDs. This is not open-ended generation. The selective-logits extension additionally compares actual greedy output tokens and final-position logits.')
figure(fig1(),'<b>Figure 1.</b> Baseline matrix multiplication dominates the reported operator profile (78.85 ms, 54.91% of reported self CUDA). Selected operator entries, FP16 B1, L256, 16 output tokens; kernel rows excluded to avoid double counting.',135)
page()
# Page 3
h('4. Results')
sub('4.1 Core comparison: precision and batching')
p('Table 3 reports the matched Phase 7 results at 256 input tokens, a representative length fixed across conditions. Table entries are condition medians except p95, accuracy and batch count. Accuracy is from a separate held-out evaluation. The original 2 × 2 design is retained while the final comparisons use a common runtime to reduce session confounding.')
metrics=[('TTFT (ms)','ttft_ms'),('TPOT (ms)','tpot_ms'),('Latency p50 (ms)','latency_ms'),('Latency p95 (ms)','latency_p95_ms'),('Prefill (tok/s)','prefill_tokens_s'),('Decode (tok/s)','decode_tokens_s'),('Total output (tok/s)','total_tokens_s'),('Requests/s','requests_s'),('Peak allocated (MiB)','peak_allocated_mib'),('Peak reserved (MiB)','peak_reserved_mib')]
data=[['Metric']+labels]+[[name]+[f'{v:,.2f}' for v in rows[col]] for name,col in metrics]+[['Accuracy (%)']+[str(int(q[(q.precision==a)&(q.batch_size==b)].accuracy.iloc[0]*100+0.001)) for a,b in keys],['Timed batches']+[str(int(v)) for v in rows.n]]
p('<b>Table 3.</b> Matched four-condition comparison, L256; throughput counts all batch members.','caption');table(data,[W*.35]+[W*.1625]*4)
figure(fig2(),'<b>Figure 2.</b> FP16 B4 nearly quadruples aggregate decode throughput relative to FP16 B1, while INT8 increases latency at either batch size. Bars are medians; whiskers show Q1–Q3 (not confidence intervals). L256; 80 timing batches at B1 and 20 at B4.',155)
p('Quantization alone saves 33.1% allocated memory (1,028.08 to 688.14 MiB) but reduces aggregate decode throughput by 79.7%. FP16 batching increases throughput by 293.5% and latency by 2.9%, with 22.7% more peak allocated memory. Combining INT8 and B4 recovers throughput compared with INT8 B1 (3.65×), but remains slower than FP16 B4 and saves 27.0% memory relative to it. The differences show that lower weight precision and higher aggregate throughput are distinct objectives.')
page()
# Page 4
h('4. Results (continued)')
sub('4.2 Scaling and memory-throughput trade-off')
p('Increasing the batch size gives more parallel work per inference step. At L256, FP16 decode throughput rises from 39.56 to 566.42 tok/s (14.32×) from B1 to B16; median request latency rises from 1.621 to 2.018 s (+24.5%). INT8 throughput similarly rises 14.16× from 8.02 to 113.55 tok/s, but is lower than FP16 at each equal batch size. The absolute 340 MiB allocation saving from INT8 remains approximately constant; its relative share falls as batch-dependent allocations grow.')
figure(fig3(),'<b>Figure 3.</b> FP16 B16 delivers the highest tested L256 decode throughput, whereas INT8 B1 has the smallest allocated memory. INT8 saves weight-related allocation at each batch size but does not improve throughput at equal batch size.',155)
figure(fig4(),'<b>Figure 4.</b> Decode throughput grows strongly with batch size for both precisions (median and IQR, L256); longer prompts amplify FP16 time-to-first-token as batch size rises. B16 has only five timed batches per length.',165)
p('Across the tested grid, FP16 B16 L512 gives the largest decode throughput (631.10 tok/s), but FP16 B16 L128 gives the largest total output throughput (529.50 tok/s). The distinction matters because prefill is included only in the latter. FP16 B16 TTFT increases from 115.92 ms at L128 to 504.59 ms at L512. The maximum observed allocated peak is 3,434.80 MiB, and no out-of-memory condition was observed through B16. These measurements do not establish the maximum feasible batch or hardware saturation.')
page()
# Page 5
h('4. Results (continued)')
sub('4.3 Selective logits: a complementary memory optimisation')
p('Phase 10 is a separate paired experiment: FP16/INT8, B1/4/16 and L128/256/512, identical prompts, alternating full/selective order, three warm-ups per mode and five passes. Full mode projects all prefill positions into vocabulary logits; selective mode requests only the final-position logits needed for greedy next-token selection. Both retain the KV cache. The returned output logits dtype remains FP16 in both weight-precision modes.')
figure(fig5(),'<b>Figure 5.</b> At B16, selective logits increasingly reduce peak allocated memory as prompt length grows, but TTFT improvements are not universal. Values are 100×(1 − median paired selective/full ratio); whiskers reverse ratio quartiles appropriately. Negative means slowdown; n=5 pairs per shown condition.',160)
p('At B16 L512 the prefill logits tensor shrinks from 2,489,319,424 to 4,861,952 bytes (512×). Peak allocated memory falls by 61.25% in FP16 and 65.01% in INT8. FP16 median TTFT improves from 599.02 to 482.15 ms, and prefill throughput rises from 13,675.59 to 16,990.63 tok/s. However, separate median end-to-end latency rises slightly (2,177.52 to 2,186.87 ms) despite a median paired latency ratio of 0.941; these estimators need not agree. The INT8 B16 L128 TTFT penalty and small sample caution against universal speed claims.')
p('All 8,064 tested greedy tokens across 126 sequence pairs matched in the 18 correctness checks; the maximum final-position prefill logit differences were 0.00390625 (FP16) and 0.0078125 (INT8). This supports observed correctness on the tested subset, not mathematical identity for arbitrary decoding or inputs. Phase 12 rechecked 1,260 raw timing records (630 pairs), with 3,240 numerical summary comparisons and zero mismatches at a relative tolerance of 1e-8 (absolute floor 1e-8).')
sub('4.4 Quality and sensitivity to answer ordering')
p('FP16 accuracy ranges from 59–60% and INT8 from 56–59% across batch sizes. No consistent monotonic degradation was observed; 100 questions cannot establish equivalence. A follow-up (Phase 11) rotates the same four choices cyclically for each question, with B1 and the original scorer, yielding 400 presentations per precision.')
table([['Correct choice position','A','B','C','D','Rotation mean'],['FP16 accuracy (%)','76','72','48','37','58.25'],['INT8 accuracy (%)','76','74','48','40','59.50']],[W*.30]+[W*.125]*4+[W*.20])
p('Both precisions exhibit a large A-to-D accuracy gap (39 and 36 percentage points). The same questions recur across rotations; labels and positions are coupled and relative distractor order is not fully controlled. This is a quality-measurement caveat, not evidence of a hardware effect or INT8 superiority.','small')
page()
# Page 6
h('5. Profiling and diagnosis')
p('To explain the speed-memory trade-off, we profiled the four initial conditions separately (L256, 16 output tokens). Figure 1 identifies matrix multiplication as the largest selected operator in the baseline. The table below compares reported self CPU and self CUDA totals from torch.profiler and GPU activity sampled with nvidia-smi in separate diagnostic runs. These quantities are not synchronized benchmark latency, do not add together, and sampled GPU activity does not measure SM occupancy.')
p('<b>Table 4.</b> Separate diagnostic evidence; GPU percentages are sample means, not hardware-counter utilisation.','caption')
table([['Condition','Self CPU (ms)','Self CUDA (ms)','Mean GPU activity (%)','Samples']]+[[l,f'{a:,.2f}',f'{b:,.2f}',f'{g.mean():.2f}',str(len(g))] for l,a,b,g in zip(labels,selfcpu,selfcuda,activity)],[W*.21,W*.20,W*.20,W*.25,W*.14])
sub('Why does INT8 reduce memory but increase latency?')
p('Weight quantization shrinks stored weights, while KV-cache and other working allocations still scale with batch and sequence length. The bitsandbytes INT8 operator path includes vector-wise quantization, dequantization and additional indexing/reduction operations. At B1 the profiler reports 432.98 ms self CUDA versus 143.59 ms for FP16, and approximately 7.03× reported self CPU time. These observations support an overhead hypothesis: for a small model and tiny batches, the extra work may exceed the benefit of reading smaller weights. They do not establish a single causal bottleneck. Profiling itself introduces overhead and the initial runs use separate Colab sessions.')
sub('Why does batching improve throughput?')
p('The FP16 B1 and B4 profiles both report 1,552 aten::mm calls and 384 attention calls, while self CUDA increases only 24.5% from 143.59 to 178.78 ms. INT8 B1/B4 each report 2,688 INT8 matrix multiplication, vectorwise quantization and dequantization calls. The stable operator counts with more requests are consistent with amortised invocation costs and reuse of loaded weights. The profiler does not directly measure DRAM traffic, achieved FLOP/s or occupancy; a bandwidth or launch-limited diagnosis would require further measurement.')
h('6. Discussion and limitations')
p('These experiments expose a practical trade-off: low-batch FP16 is a reasonable latency-oriented choice for ready requests, while larger FP16 batches increase aggregate capacity if memory and latency budgets allow. INT8 is useful when weight memory is the binding constraint and slower responses are acceptable. Selective logits reduce avoidable prefill allocation when only the final-position logits are needed. None of these recommendations determines a globally optimal serving policy, because request waiting time and hardware capacity constraints are not measured.')
p('The two primary interventions affect different parts of the system. Batching increases simultaneous work and KV-cache requirements, while weight quantization changes storage and the computation path. Selective logits changes output materialisation rather than weight precision. Their gains and costs must be evaluated separately, not added or multiplied across different experiments.')
page()
# Page 7
h('6. Discussion and limitations (continued)')
p('<b>External validity.</b> One small model, one GPU architecture and one INT8 implementation are tested. Model size, newer accelerator kernels or other quantization methods may change the balance. The experiment is GPU-resident and uses synthetic equal-length inputs, fixed 64-token generation and ready static batches. It excludes tokenization, CPU–GPU transfer, network, queueing, real request arrivals, EOS stopping and mixed-length serving. Peak allocated GPU memory describes PyTorch allocations, not total device usage; reserved memory differs.')
p('<b>Measurement validity.</b> The initial precision/batch runs occur in separate Colab sessions, and Phase 7 reduces this confound but retains a fixed FP16-then-INT8 order. Only five timed B16 batches per length limit tail reliability. Diagnostic activity sampling uses different windows; it is not evidence of utilisation superiority or memory saturation. The archived completed runs retain variability; the partial Phase 4 CSV block and incomplete Phase 7 run are excluded, not treated as outliers.')
p('<b>Quality validity.</b> Restricted ARC-Easy scoring, a small held-out set and position sensitivity limit conclusions about language-model quality. Cyclic rotations are repeated measures, not independent trials. No significance or formal equivalence test is claimed. Selective-logits greedy-token agreement is limited to the correctness subset. The Phase 10 raw timing audit did not individually re-audit correctness JSON files.')
h('7. Related work')
p('Dettmers et al. [3] introduce LLM.int8(), using vector-wise quantization and a mixed-precision treatment of outlier features. Their work motivates smaller weight storage while retaining task performance. Our study tests the practical latency-memory trade-off of an INT8 implementation on a small model and T4 rather than replicating their large-model setting. The overhead seen here is consistent with a precision path that does additional processing, but the experiments cannot isolate its costs.')
p('Kwon et al. [4] propose PagedAttention and vLLM to make KV-cache allocation more efficient and support high-throughput serving. Their system motivates our observation that memory and available batching capacity interact. Our static, synchronous benchmark is deliberately simpler: it does not implement PagedAttention, continuous batching or a production queue. Thus its throughput measurements are not directly comparable to vLLM serving results. ARC [2] provides the fixed science-question quality task, not a general measure of conversational quality.')
h('8. Conclusion and future work')
p('On the tested Qwen2.5-0.5B-Instruct/T4 stack, INT8 reduces peak allocated GPU memory but substantially worsens inference latency. Static FP16 batching is the strongest observed technique for improving aggregate decode throughput; it delivers 3.93× at B4 and 14.32× at B16 relative to B1 (L256), with modest relative increases in request latency. The measured quality changes are small but not proof of equivalence. Selective logits further reduce memory in a separate paired experiment without changing tested greedy outputs; latency effects vary.')
p('Next steps are to benchmark larger models and alternative GPU/INT8/INT4 kernels, test dynamic and continuous batching under variable request arrival rates, randomise and repeat conditions across sessions, and measure GPU counters and energy per token. More varied quality tasks and position-balanced scoring would improve the evaluation. The central lesson is that inference optimisation must be evaluated jointly against latency, throughput, memory and quality on the target hardware, not inferred from bit width alone.')
page()
# Page 8: references and appendix, not included in body page count
h('References')
p('[1] Qwen Team et al. (2024). <i>Qwen2.5 Technical Report.</i> arXiv:2412.15115. <link href="https://arxiv.org/abs/2412.15115" color="#235580">https://arxiv.org/abs/2412.15115</link>')
p('[2] Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., &amp; Tafjord, O. (2018). <i>Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge.</i> arXiv:1803.05457. <link href="https://arxiv.org/abs/1803.05457" color="#235580">https://arxiv.org/abs/1803.05457</link>')
p('[3] Dettmers, T., Lewis, M., Belkada, Y., &amp; Zettlemoyer, L. (2022). <i>LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.</i> NeurIPS. <link href="https://arxiv.org/abs/2208.07339" color="#235580">https://arxiv.org/abs/2208.07339</link>')
p('[4] Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., &amp; Stoica, I. (2023). <i>Efficient Memory Management for Large Language Model Serving with PagedAttention.</i> SOSP. <link href="https://arxiv.org/abs/2309.06180" color="#235580">https://arxiv.org/abs/2309.06180</link>')
p('[5] YZM 513, <i>Project 2 (Final Project): Hardware-Aware AI Systems</i>, Fall 2026. Course project brief; Track B and Sections 3, 5–7.')
h('Appendix A. Reproducibility and source inventory')
p('Repository: <link href="https://github.com/OsmanTurgut2335/LLM-Inference-Optimization" color="#235580">github.com/OsmanTurgut2335/LLM-Inference-Optimization</link>. The README gives execution order and separates completed results from incomplete attempts. The setup pins the observed Colab environment (Python patch versions can vary). Model revision: '+(ROOT/'benchmarks/02_setup/model_revision.txt').read_text().strip()+'.')
p('Core dependencies: torch 2.14.1+cu130; transformers 5.24.1; accelerate 1.16.0; bitsandbytes 0.50.2; datasets 5.0.1; pandas 2.2.3; matplotlib 3.10.0. Retain the matching CUDA-enabled PyTorch installation. The full fresh installation has not been independently retested.')
table([['Evidence','Location in repository'],['Configuration and shared code','configs/experiment.json; requirements.txt; src/benchmark.py; notebooks/'],['Main results and figures 2–4','analysis/scaling_comparison.csv; benchmarks/07_scaling/run_02/timed_attempts/attempt_01/ (scaling_summary.csv, quality_summary.csv, condition_status.csv)'],['Baseline and diagnostics','benchmarks/03_fp16_baseline through 06_int8_batching, run_01; profiler_table.txt; gpu_utilization.csv; nvidia-smi logs'],['Selective logits and Figure 5','benchmarks/10_selective_logits/run_01/ (paired_ratios.csv, performance_summary.csv, correctness_summary.csv)'],['Position sensitivity','benchmarks/11_answer_position_bias/run_01/; docs/phase11_position_bias_results.md'],['Audit and interpretation','docs/phase12_audit_and_extension_figures.md; docs/phase13_final_analysis.md; development log'],['Report generation','reports/build_final_report.py (CPU-only; reads archived CSVs and profiler tables)']],[W*.29,W*.71])
p('Original large raw files, traces and JSON metadata are retained in Drive; repository results notes link the corresponding folders. Phase 8 development log records the Phase 7 raw/quality audit. Phase 12 records the separate Phase 10 timing audit. AI assistance was used for code development, analysis and writing; numerical experimental claims are based on archived project runs, not external benchmark results.','small')

def footer(canvas, doc):
    canvas.saveState();canvas.setFont('DS',8);canvas.setFillColor(colors.HexColor(muted));canvas.drawString(44,25,'YZM 513 | Hardware-Aware AI Systems');canvas.drawRightString(A4[0]-44,25,str(doc.page));canvas.setStrokeColor(colors.HexColor('#d4dfe6'));canvas.line(44,37,A4[0]-44,37);canvas.restoreState()
doc=SimpleDocTemplate(str(PDF),pagesize=A4,rightMargin=44,leftMargin=44,topMargin=39,bottomMargin=48,title='Hardware-Aware LLM Inference Optimization',author='Osman Eren Turğut')
doc.build(story,onFirstPage=footer,onLaterPages=footer);print(PDF)
