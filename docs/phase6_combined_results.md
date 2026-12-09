# Phase 6 — Combined INT8 and batching results

Drive run: https://drive.google.com/drive/folders/1TWFw_ckR5Rg3HoPNiyXuJ3ZJzep-X1b8 . Completed attempt_01, 120 batch rows, 480 unique input/repeat pairs, 100 quality questions. Seven original CSV/TXT files committed; original JSONs and 254 MB trace remain in Drive.

| Prompt tokens | Median latency ms | Decode tok/s | Peak allocated MiB | P95 latency ms |
|---:|---:|---:|---:|---:|
|128|9504.419|26.984|765.716|14017.914|
|256|9682.678|26.596|920.982|10017.803|
|512|9616.534|27.066|1232.006|10208.692|

At 256 tokens: TTFT 214.965 ms, TPOT 150.398 ms, prefill 4763.577 tok/s. Relative to INT8 B1, 3.44x aggregate decode throughput; median latency rises approximately 16.5%. Relative to FP16 B4, approximately 27% lower peak allocated memory but 5.36x median latency. Total timed inference across all 480 requests: 1158.075 s, excluding setup, warmup, quality and profiling. GPU activity mean 18.16%, max 59%, 451 samples, mean power 35.05 W.

Quality 56/100. Compared to FP16 B1: 55 both correct, 40 both wrong, 4 lost correct, 1 gained correct, 8 changed choices. Compared to INT8 B1: 53 both correct, 39 both wrong, 5 lost, 3 gained, 9 changed. Compared to FP16 B4: 55 both correct, 39 both wrong, 5 lost, 1 gained, 9 changed. A/B/C/D 40/33/14/13. Small held-out sample; no claim of statistically established accuracy decline or position bias.

Profiler (256 input/16 output): 2688 int8 vectorwise quant and dequant calls, same as INT8 B1. Self CUDA time 555.596 ms vs 432.979 ms; quant 41.637 vs 24 ms, dequant 25.169 vs 16.176 ms. Consistent with amortization but not complete causal attribution. Different Colab sessions limit conclusions. FP16 B4 remains fastest among measured conditions; INT8 B1 minimizes measured peak memory. Next: scaling and matched same-session comparison.
