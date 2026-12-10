# Phase 8 — Analysis plan and figure interpretation

Primary source: completed Phase 7 run_02, matched 16-input subset, FP16 then INT8 in one T4 runtime. Metadata confirms model revision, package versions, workload hashes, 64 generated tokens, five repetitions. All 30 condition statuses complete; 930 timed batches and 2400 request evaluations. Earlier full-workload runs are separate supporting evidence, not pooled.

Figure generator: python analysis/generate_figures.py (CPU only). Six PNG and SVG plots, generated from committed CSVs. First two show median and IQR. Figures 1–3 and 6 use 256-token prompts; Figure 4 uses FP16 all three lengths; Figure 5 uses 100 ARC-Easy questions per precision/batch condition.

1. Decode throughput rises nearly linearly: FP16 B1→B16 39.56→566.42 tok/s (14.32x), INT8 8.02→113.55 (14.16x).
2. Latency increases modestly relative to aggregate work: FP16 1.621→2.018 s; INT8 8.016→9.310 s. No queueing/network costs measured.
3. INT8 saves ~340 MiB at 256 input tokens. Relative savings fall from 33.1% to 15.5% as batch grows; consistent with unquantized KV cache and intermediate allocations.
4. FP16 B16 TTFT grows from 115.925 to 504.592 ms as input grows from 128 to 512 tokens.
5. Accuracy ranges FP16 59–60%, INT8 56–59%; no monotonic trend established. Same 100 questions, not independent samples across configurations.
6. Memory-throughput tradeoff: FP16 B16 highest aggregate decode throughput among 256-token conditions; INT8 B1 lowest allocated memory. Do not claim global optimum or saturation.

Profiling evidence (separate Phase 3–6 diagnostics, 256 input and 16 output tokens): FP16 B1/B4 aten::mm calls 1552/1552 and self CUDA total 143.589/178.784 ms. INT8 B1/B4 self CUDA 432.979/555.596 ms, int8 quant/dequant calls 2688 each. Additional quantization, dequantization, outlier handling and indexing are plausible overheads. Operator and kernel rows can overlap; do not add them. GPU activity from nvidia-smi is not occupancy or achieved FLOPs. No measured bandwidth counters, so memory-bound explanation is a hypothesis rather than proven diagnosis.

Limitations: fixed precision order, separate earlier sessions, synthetic fixed-length GPU-resident workload, small model and held-out sample, only five batch-16 timing observations per prompt length. Phase 7 raw rows not independently audited yet. Figure script created, not yet executed. Incomplete run_01 excluded; Drive connector rejected folder trash operation.

Next: execute figure script, audit raw evidence, verify figures and prepare report/presentation.
