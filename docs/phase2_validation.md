# Phase 2 — Validation (2026-12-08)

Successful Colab run on Tesla T4 (15360 MiB reported by nvidia-smi). Both precisions generated the correct smoke-test answer; INT8 loading flag was true. Allocated memory after generation: FP16 996618752 bytes, INT8 640137728 bytes. These are snapshots, not peak memory or timed benchmark results.

Drive artifacts inspected: 96 unique synthetic inputs, 32 each at lengths 128, 256, 512; every input length verified. ARC-Easy quality sample has 100 unique four-choice examples; label counts A=22 B=25 C=28 D=25. Synthetic inputs control length but do not represent natural language requests. Quality set must remain held out.

Environment and model revision recorded in benchmarks/02_setup. Main benchmarking still pending. The pinned package versions describe the observed environment; a fresh installation has not yet been tested. Full workloads and GPU log remain in Drive benchmarks/02_setup.
