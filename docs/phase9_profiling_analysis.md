# Phase 9 – Post-experiment profiling analysis

Added after the initial experiments and theoretical review. No new GPU runs. Four original profiler tables (phases 3–6), each with 256 input and 16 output tokens, were re-read. Profiles are from separate runs, not synchronized wall-clock benchmarks.

| Condition | Self CPU ms | Self CUDA ms |
|---|---:|---:|
| FP16 B1 | 554.847 | 143.589 |
| FP16 B4 | 616.441 | 178.784 |
| INT8 B1 | 3899 | 432.979 |
| INT8 B4 | 3626 | 555.596 |

FP16 B1 aten::mm is 78.852 ms (54.91% reported self CUDA). FP16 B4 mm is 97.073 ms; both have 1552 calls. Attention has 384 calls in both. INT8 matmul, vectorwise quant and dequant each have 2688 calls at both batch sizes. B1 to B4 self CUDA increases by 24.5% (FP16) and 28.3% (INT8), consistent with sharing operator invocation costs across requests. INT8 B1 reported CPU and CUDA totals are approximately 7.03x and 3.02x FP16 respectively. This supports an overhead hypothesis, not causal isolation or proof of memory/compute bound. Do not sum operator and associated kernel rows or CPU and GPU totals.

Run `python analysis/profile_analysis.py` to recreate the figures and CSVs from original tables. Report figure 07_baseline_profile replaces or combines with an earlier figure to respect the 4–6 figure limit. Figure 08_profile_comparison is supporting evidence. Locally rendered figures use the same selected source values; styling may differ. Raw Chrome traces remain on Drive; timeline analysis has not been completed. No new hardware-counter evidence.

Next: Phase 10 selective logits correctness and benchmark; Phase 11 answer-position sensitivity. Both are post-experiment extensions, not part of the initial plan.
