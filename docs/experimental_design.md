# Phase 1 — Experimental design

Course basis: Week 8 asynchronous GPU timing; Week 9 memory hierarchy, arithmetic intensity and profiling; Week 10 GPU idle time and batching; Week 12 low precision; Week 13 inference, prefill, decode and KV caching.

Hypotheses: INT8 reduces stored weight bytes but conversion and kernel overhead may offset speed gains. Batching can reuse weights across requests and improve aggregate throughput, while latency and KV-cache memory may rise. These are hypotheses, not measured results.

Use model.eval() and torch.inference_mode(). Keep the same model revision, GPU, token inputs, generation settings and evaluation procedure. Synchronize before and after timed GPU operations. Report warm steady-state performance separately from loading. Use profiler traces in separate runs to avoid overhead in timings. GPU utilization alone does not establish efficiency.

For FP16 KV cache, theoretical bytes = 2 × layers × KV heads × head dimension × 2 × cached tokens × batch. Derive dimensions from the loaded model config. Actual peak allocation includes weights and temporary tensors. Compare the four main conditions and scaling runs; report negative results honestly.
