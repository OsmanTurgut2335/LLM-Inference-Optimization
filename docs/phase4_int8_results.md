# Phase 4 — INT8 results

Run 20261208T150956845608Z. Tesla T4, identical model revision, package versions, workload hashes and config to Phase 3. Separate Colab session; host/runtime variability remains a confound.

| Prompt tokens | FP16 median latency ms | INT8 median latency ms | INT8/FP16 latency | FP16 peak allocated MiB | INT8 peak allocated MiB | Memory reduction |
|---:|---:|---:|---:|---:|---:|---:|
|128|1583.511|8513.896|5.377|990.170|651.796|34.17%|
|256|1576.452|8309.448|5.271|1028.079|689.708|32.91%|
|512|1563.548|8308.317|5.314|1105.708|767.341|30.60%|

At 256 tokens, median TTFT 28.942 -> 146.942 ms, TPOT 24.562 -> 129.501 ms, decode 40.712 -> 7.722 tok/s (-81.03%), p95 latency 2054.350 -> 8765.725 ms. Mean sampled GPU activity 35.63 -> 18.86% (84 vs 381 samples), mean power approximately 36 W in both diagnostic runs. GPU activity is not occupancy.

Quality: FP16 59/100, INT8 58/100. Both correct 54, both wrong 37, FP16-only correct 5, INT8-only correct 4. Ten changed choices. INT8 A/B/C/D predictions 38/30/16/16 vs FP16 42/29/15/14. No established position bias or significant quality difference from this small sample.

Profiler (256 input, 16 output): self CUDA total 143.589 -> 432.979 ms; self CPU total 554.847 ms -> 3.899 s. INT8 vectorwise quant 24.000 ms and dequant 16.176 ms self CUDA, plus indexing/reductions and int8 matmul. Evidence of extra processing; not proof of sole causal mechanism. Small model and batch one may amplify overhead. Batching to test amortization. Do not sum overlapping operator/kernel entries.

Data integrity: original raw CSV contains 48 partial rows, repeated header, then 480 complete unique input/repeat pairs. Preserve original. performance_complete.csv isolates final block, whose medians match notebook summary exactly. Future runs should open raw output in write mode or create a new run directory when restarting a timed cell. No values fabricated or outliers removed from complete block.

Drive original run: https://drive.google.com/drive/folders/1gIvzF7lv822N9R-dg2LBRxqUIWS8K1VQ . Full 228 MB profiler trace and original JSON files retained in Drive. Six source text/CSV files and cleaned complete CSV committed.

Conclusion: this bitsandbytes INT8 configuration reduces memory but substantially worsens latency on T4 at batch 1. Not a universal conclusion about INT8. Repeat matched conditions within one session for final robustness if resources permit.
