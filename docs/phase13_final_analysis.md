# Phase 13 — Final comparative analysis, conclusion and future work

## Scope and evidence selection
Research question (README): How do INT8 weight quantization and static batching affect latency, throughput, GPU memory and answer accuracy of Qwen2.5-0.5B-Instruct on a Colab NVIDIA T4?

Use completed Phase 7 run_02/attempt_01 as the primary comparison, not pooled results from separate Phase 3–6 sessions. All 30 timed conditions complete; 930 batch rows, 2400 request evaluations, no OOM. The Phase 8 development log records a subsequent audit of all 930 timing rows, 2,400 request/repeat memberships and 1,000 quality predictions. The original Phase 7 results note described the earlier summary-only check. These raw files were not re-audited during final report assembly. Same model, GPU session, greedy decoding, KV cache, synthetic prompt lengths 128/256/512 and 64 generated tokens. Phase 9 profiles and Phase 10–11 extensions are separate supporting experiments. Phase 12 audited Phase 10 raw timing, not the entire project's raw data.

## Final comparison — original 2 × 2 conditions
Matched 256-input-token setting; median values except P95 and accuracy. Accuracy separately assessed via restricted next-token scoring on the same 100 ARC-Easy questions (not generated answer quality).

| Metric | FP16 B1 | INT8 B1 | FP16 B4 | INT8 B4 |
|---|---:|---:|---:|---:|
| Decode throughput (aggregate tok/s) | 39.56 | 8.02 | 155.67 | 29.28 |
| Median latency (ms) | 1620.70 | 8015.68 | 1667.17 | 8820.46 |
| TTFT (ms) | 28.94 | 139.89 | 48.84 | 202.68 |
| TPOT (ms) | 25.28 | 124.70 | 25.70 | 136.63 |
| Request P95 latency (ms) | 2122.94 | 8402.77 | 2103.21 | 9040.31 |
| Peak allocated GPU memory (MiB) | 1028.08 | 688.14 | 1260.97 | 921.04 |
| Accuracy (%) | 59 | 58 | 60 | 56 |
| Timed batches at L256 | 80 | 80 | 20 | 20 |

Relative to FP16 B1 (ratios of condition medians, not paired sample ratios):

| Condition | Decode throughput change | Median latency change | Peak allocated memory change |
|---|---:|---:|---:|
| INT8 B1 | -79.7% | +394.6% | -33.1% |
| FP16 B4 | +293.5% | +2.9% | +22.7% |
| INT8 B4 | -26.0% | +444.2% | -10.4% |

At B4, INT8 saves 27.0% allocated memory relative to FP16 B4 but is slower. Batching INT8 B1 to B4 gives 3.65x aggregate decode throughput and 10.0% greater median latency; it does not overcome the INT8 latency penalty relative to FP16. This implementation is a memory-saving option, not a speed optimization on this tested hardware/model.

## Scaling — 256 input tokens

| Batch | FP16 decode tok/s | INT8 decode tok/s | FP16 latency ms | INT8 latency ms | FP16 peak MiB | INT8 peak MiB | FP16/INT8 accuracy (%) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 39.56 | 8.02 | 1620.70 | 8015.68 | 1028.08 | 688.14 | 59/58 |
| 2 | 79.56 | 15.02 | 1613.80 | 8564.69 | 1105.71 | 765.77 | 59/58 |
| 4 | 155.67 | 29.28 | 1667.17 | 8820.46 | 1260.97 | 921.04 | 60/56 |
| 8 | 307.87 | 58.82 | 1752.97 | 8859.15 | 1571.98 | 1232.07 | 59/58 |
| 16 | 566.42 | 113.55 | 2018.14 | 9310.03 | 2193.52 | 1853.62 | 59/59 |

FP16 B16 vs B1: 14.32x aggregate decode throughput at 24.5% higher latency and 113.4% greater peak allocated memory. INT8 B16 vs B1: 14.16x throughput and 16.2% greater latency. INT8 memory reduction at equal batch size falls from 33.1% at B1 to 15.5% at B16, broadly constant absolute saving (~340 MiB at L256). This is consistent with quantizing weights while other allocations grow with workload. Largest observed decode throughput: FP16 B16 L512 (631.10 tok/s); largest total generation throughput: FP16 B16 L128 (529.50 tok/s). No OOM up to B16; no evidence of a maximum feasible or globally optimal batch. B16 has only five timed batches per length.

## Mechanistic evidence — Phase 9 (separate profiles)
FP16 self CUDA 143.589 -> 178.784 ms between B1 and B4; INT8 432.979 -> 555.596 ms. FP16 aten::mm 1552 calls at either batch; INT8 vectorwise quant/dequant and int8 matmul 2688 calls each at either batch. Extra quantization/dequantization and associated processing, and amortization of operator invocations, are plausible explanations supported by the profiles. Profiles do not isolate causality, measure achieved bandwidth or prove compute/memory boundedness. Sampled GPU activity is not SM occupancy.

## Post-experiment extension — Phase 10 selective logits
At B16 L512 (separate, paired Phase 10 experiment), prefill returned logits tensor 2,489,319,424 -> 4,861,952 bytes (512x smaller; FP16 logits dtype in both precision modes). Peak allocated memory: FP16 3601648640 -> 1395579904 bytes (61.25% reduction); INT8 3250182656 -> 1137382400 bytes (65.01% reduction). FP16 median TTFT 599.02 -> 482.15 ms (19.51% reduction); prefill throughput 13675.59 -> 16990.63 tok/s (+24.24%). Separate median end-to-end latency 2177.52 -> 2186.87 ms, while median paired latency ratio 0.94085; these are different estimators (n=5), not evidence of universal latency speedup. INT8 B16 L128 TTFT increased. Memory savings observed in all 18 matched configurations; 8064 greedy tokens matched across 126 tested sequence pairs, not a guarantee for arbitrary prompts/decoding. Phase 12 raw timing audit: 1260 rows, 630 matched pairs, 3240 recomputed numeric comparisons, zero mismatches; per-input correctness JSON files not independently re-audited. Do not combine Phase 7 and 10 condition values into a single directly ranked experiment.

## Answer quality and position sensitivity — Phase 11
Original ARC-Easy accuracy 59% FP16 vs 58% INT8 at B1; across all tested batch sizes 59–60% vs 56–59%. No monotonic batch degradation or evidence sufficient to establish equivalence/superiority. Four cyclic rotations of the same 100 questions yield average accuracy 58.25% vs 59.50%; correct-in-A accuracy 76% vs 76%, correct-in-D 37% vs 40%. A–D gap 39 and 36 percentage points. Similar early-position sensitivity in both precisions; no causal attribution to label vs order, no independent-sample significance claim. Treat as ancillary measurement limitation and separate potential research direction, not the core hardware conclusion.

## Final answer to research question (presentation-ready)
On the tested Qwen2.5-0.5B-Instruct and NVIDIA T4 configuration, INT8 weight quantization traded lower peak allocated GPU memory for substantially slower inference. At B1 and 256 input tokens it reduced allocated memory by 33.1% but increased median latency by 4.95x. Static FP16 batching was the most effective observed strategy for increasing aggregate decode throughput: B4 achieved 3.93x throughput with 2.9% higher median latency, and B16 achieved 14.32x throughput with 24.5% higher median latency. INT8 batching recovered aggregate throughput relative to INT8 B1 but remained slower than FP16 at equal batch sizes. Restricted ARC-Easy accuracy was broadly similar descriptively, but the sample does not establish equivalence. Selective logits were a complementary memory optimization, providing substantial savings at long prompts and large batches without changing tested greedy output tokens; latency gains were configuration-dependent. Hardware-aware optimization must consider latency, throughput, memory and quality jointly; reduced precision does not necessarily imply faster inference.

For interactive service prioritize low-batch FP16 based on measured TTFT/latency; for ready parallel workloads with enough memory, larger FP16 batches improve aggregate throughput. B4 is a practical illustrative compromise, not a universal optimum. INT8 is relevant where weight memory is a binding constraint and the latency penalty is acceptable. Selective logits are promising for reducing prefill allocations when only final-position logits are needed.

## Limitations
- External validity: one small model, one T4 GPU, one software stack (bitsandbytes INT8), Colab runtime; cannot generalize INT8 slowdown or batching gains to other models, architectures or kernels.
- Timing scope: GPU-resident fixed-length synthetic workload; excludes tokenization, transfer, network, request queue and variable-length/EOS behavior; not end-user serving latency. Static batching only.
- Statistical robustness: five repeats and only five timed batches for B16 at each length; tail estimates are descriptive; separate Phase 3–6 sessions and fixed precision order in Phase 7 may introduce runtime/order effects. Phase 10 uses alternating pairs but some conditions have small n.
- Quality: 100 ARC-Easy questions, restricted next-token choices, no broad/free-form validation or formal equivalence test; position sensitivity and four cyclic rotations do not isolate labels from ordering or fully control distractor order.
- Hardware inference: PyTorch peak allocated memory is not total VRAM/reserved memory; sampled activity is not occupancy; profiles are separate from timing and lack counter-based attribution, trace timeline analysis, power/energy conclusions or saturation evidence.
- Selective logits: correctness subset and greedy output only; no universal correctness/speedup or direct comparison across different phase workloads. Timing audited; correctness JSON not individually re-audited.

## Future work (not completed experiments)
1. Replicate with larger models and different GPUs; compare optimized INT8/INT4 kernels and inference runtimes with matched precision, workload and software controls.
2. Evaluate continuous/dynamic batching, varied request arrival rates, variable prompt/output lengths, queueing, TTFT and tail-latency service constraints; test larger batches until capacity or service constraints are reached.
3. Repeat randomized/interleaved precision and batch trials across sessions with more repetitions; report paired uncertainty and robust tail estimates.
4. Use GPU counters and timeline analysis to distinguish launch, quantization, compute and memory-traffic costs; measure peak allocated/reserved/total GPU memory and energy per token separately.
5. Extend selective-logits experiments to longer contexts, different models and numerical/decoding modes; test interactions with quantization and batching within one controlled design.
6. Expand quality benchmarks and position-balanced evaluations; pursue label/order sensitivity as a separate research question if desired, rather than extending the present hardware-focused study.

## Evidence
- [Phase 7 results](phase7_scaling_results.md) and [matched comparison CSV](../analysis/scaling_comparison.csv)
- [Phase 9 profiling](phase9_profiling_analysis.md)
- [Phase 10 selective logits](phase10_selective_logits_results.md)
- [Phase 11 position sensitivity](phase11_position_bias_results.md)
- [Phase 12 audit](phase12_audit_and_extension_figures.md)

No additional GPU experiments were run for this analysis. Results are based on archived evidence; the Phase 14 README, development log and report generator document the final handoff.
