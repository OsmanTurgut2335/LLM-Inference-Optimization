# Phase 5 — FP16 static batching results

Drive run: 05_fp16_batching/run_01, timed_attempts/attempt_01. Verified 120 batch rows, 480 unique input/repeat pairs, 40 batches per prompt length. Completion pointer attempt_01.

| Prompt tokens | Median latency ms | Decode tok/s | Peak allocated MiB | P95 latency ms |
|---:|---:|---:|---:|---:|
|128|1784.880|143.879|1105.712|2455.996|
|256|1807.453|143.412|1260.970|2341.512|
|512|2087.847|128.546|1571.985|5032.046|

At 256 tokens, relative to FP16 B1: 3.523x aggregate decode throughput, 14.65% higher median request latency, 22.65% higher peak allocated memory. TTFT 49.659 ms; TPOT 27.892 ms; prefill 20620.649 tok/s. Sum of measured inference intervals across all 480 requests: 264.317 s vs 837.162 s, 3.167x speedup (68.43% less time); excludes setup, warmup, quality and profiling.

Quality: 60/100 vs 59/100. 59 both correct, 40 both wrong, one B4-only correct, zero B1-only correct; 99 identical choices. A/B/C/D counts 42/28/15/15. Small numerical/padding or kernel differences possible; no demonstrated accuracy improvement.

GPU diagnostic: 123 samples, mean activity 24.60%, max 62%, mean power 36.77 W, vs B1 mean 35.63% and max 44%. Activity is not occupancy or achieved FLOPS. Different Colab sessions and sampling windows limit causal attribution. Profiler 256 input/16 output: self CUDA total 178.784 ms vs 143.589 ms; aten::mm 97.073 ms vs 78.852 ms, both 1552 calls; CUTLASS FP16 tensor-op kernel prominent. Evidence consistent with amortizing launches and weight reuse, not direct proof of bandwidth saturation. 512-token tail latency and long outliers remain. Preserve all complete measurements.

Seven original text/CSV evidence files committed, full trace and JSON originals remain in Drive. An empty legacy fp16_batch4 folder from the pre-rename failed setup exists; it has no experiment data. Do not use it.

Drive: https://drive.google.com/drive/folders/1OZfFDx29rMvs0r4-YqvH_OuBiJPOBE6k
Next: INT8 batch 4.
