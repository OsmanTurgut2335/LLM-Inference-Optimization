# LLM Inference Optimization

YZM 513 Project 2 — Hardware-Aware AI Systems (Track B).

## Research question
How do INT8 weight quantization and static batching affect latency, throughput, GPU memory and answer accuracy of Qwen2.5-0.5B-Instruct on a Colab NVIDIA T4?

## Experimental design
| Condition | Precision | Batch |
|---|---|---|
| Baseline | FP16 | 1 |
| Quantization | INT8 | 1 |
| Batching | FP16 | 4 |
| Combined | INT8 | 4 |

Scale batch sizes 1, 2, 4, 8, 16 and prompt lengths 128, 256, 512. Use greedy decoding and KV cache in all conditions. Benchmark fixed-length generation separately from held-out question accuracy. Warm up three times and repeat at least five times. Record median, spread, request p95, TTFT, TPOT, prefill/decode throughput, peak GPU memory and GPU utilization. Profile separately from timed runs.

## Workflow
- Phase 0: proposal
- Phase 1: theoretical background and design
- Phase 2: environment, workload and smoke tests
- Phase 3–6: baseline and interventions
- Phase 7–9: scaling, analysis, report and presentation

## Getting started
Open the Phase 2 notebook in Colab once available, select a T4 GPU and run the setup and smoke tests. Save the environment and model revision before the main benchmark. The dependency list is provisional until validated in Colab; the final versions will be pinned from the successful run.

No experimental results have been collected yet.

## Benchmark folders

- `benchmarks/02_setup/` — setup and smoke checks
- `benchmarks/03_fp16_baseline/run_01/` — FP16, batch 1
- `benchmarks/04_int8_quantisation/run_01/` — INT8, batch 1
- `benchmarks/05_fp16_batching/` — FP16, batch 4 (planned output)
- `benchmarks/06_int8_batching/` — INT8, batch 4 (planned output)
- `benchmarks/07_scaling/` — scaling (planned output)

New experiments use numbered runs; timestamps remain in metadata. Original run identifiers in historical result notes refer to the same preserved data.
