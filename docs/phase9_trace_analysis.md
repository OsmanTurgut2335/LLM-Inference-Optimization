# Phase 9 – Trace analysis (post-experiment extension)

Original Drive Chrome traces: FP16 B1 `1aFfX_RjrsOt0ismwvLPomQMdSDP5UuLU` (67,585,357 bytes), INT8 B1 `1Ne40jdLpAG-9gwORw6mAAiy5x5q330dx` (228,048,393 bytes). Both profile 256 prompt and 16 output tokens. No additional GPU runs.

| Metric | FP16 | INT8 |
|---|---:|---:|
| Complete kernel events | 16545 | 50177 |
| First-to-last kernel span (ms) | 781.483 | 4289.699 |
| Union of kernel intervals (ms) | 143.531 | 419.683 |
| Kernel interval coverage (%) | 18.366 | 9.784 |
| cudaLaunchKernel events | 16497 | 49903 |
| cudaMemcpyAsync events | 16 | 6729 |
| cudaStreamSynchronize events | 16 | 4868 |

Method: select traceEvents with cat=kernel and ph=X, sort intervals [ts,ts+dur], merge overlapping intervals, divide union duration by first-to-last kernel span. Timestamps are microseconds. Count named cuda_runtime events. Coverage is not hardware occupancy/utilization; gaps may include copies, CPU work, profiler overhead or other activities. Separate profiled runs are not uninstrumented benchmark timings. The higher launch and synchronization counts support, but do not prove, the overhead explanation. No Perfetto GUI inspection or causal isolation performed.

Phase 9 core analysis complete. Phase 10 selective logits and Phase 11 answer-position bias remain the only planned experimental extensions.
