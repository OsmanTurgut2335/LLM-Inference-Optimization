# Hardware-Aware LLM Inference Optimization

YZM 513 Project 2 — Hardware-Aware AI Systems, Track B, Fall 2026.  
Author: Osman Eren Turğut.

**Status (16 December 2026):** Experiments, final analysis, audit documentation and academic report completed. Presentation and live/recorded demonstration remain.

## Research question

How do INT8 weight quantization and static batching affect latency, throughput, GPU memory and answer accuracy of Qwen2.5-0.5B-Instruct on a Colab NVIDIA T4?

## Experimental design and environment

| Condition | Weight precision | Static batch |
|---|---|---:|
| Baseline | FP16 | 1 |
| Quantization | INT8 | 1 |
| Batching | FP16 | 4 |
| Combined | INT8 | 4 |

Phase 7 extends this to B1/2/4/8/16 and prompt lengths 128/256/512 tokens (30 timing conditions). Greedy decoding, 64 generated tokens and KV cache are fixed. Three warm-ups and five timed passes, synchronized GPU timing; the completed matched run uses 16 requests per pass. Quality is measured separately on 100 fixed ARC-Easy questions using restricted next-token scoring. Metrics include median and quartile spread, request P95, TTFT, TPOT, prefill/decode throughput and peak allocated/reserved GPU memory. Profiling and sampled GPU activity are collected separately from main timing.

Observed setup: Tesla T4 (Colab), Python 3.13.16, CUDA 13.0, torch 2.14.1+cu130, transformers 5.24.1, accelerate 1.16.0, bitsandbytes 0.50.2, datasets 5.0.1, pandas 2.2.3 and matplotlib 3.10.0. See [requirements](requirements.txt), [environment](benchmarks/02_setup/environment.json), [model revision](benchmarks/02_setup/model_revision.txt), [configuration](configs/experiment.json) and archived nvidia-smi logs. Preserve the CUDA-enabled PyTorch installation; a fresh installation was not independently retested.

## Final matched results

Primary evidence: Phase 7 run_02/timed_attempts/attempt_01, 256 prompt tokens; median except P95 and accuracy.

| Metric | FP16 B1 | INT8 B1 | FP16 B4 | INT8 B4 |
|---|---:|---:|---:|---:|
| Aggregate decode throughput (tok/s) | 39.56 | 8.02 | 155.67 | 29.28 |
| Request median latency (ms) | 1620.70 | 8015.68 | 1667.17 | 8820.46 |
| TTFT (ms) | 28.94 | 139.89 | 48.84 | 202.68 |
| TPOT (ms) | 25.28 | 124.70 | 25.70 | 136.63 |
| Request P95 latency (ms) | 2122.94 | 8402.77 | 2103.21 | 9040.31 |
| Peak allocated GPU memory (MiB) | 1028.08 | 688.14 | 1260.97 | 921.04 |
| ARC-Easy accuracy (%) | 59 | 58 | 60 | 56 |

- INT8 B1 reduces allocated memory by 33.1% but increases median latency by 4.95×; quantization is not a speed optimization on this tested stack.
- FP16 B4 achieves 3.93× aggregate decode throughput with 2.9% higher median request latency than FP16 B1. FP16 B16 at L256 achieves 14.32× throughput with 24.5% higher latency; no maximum feasible batch was established.
- INT8 batching improves aggregate throughput relative to INT8 B1, but remains slower than FP16 at equal batch sizes.
- Phase 10 is a separate paired experiment: selective logits reduce allocated memory at B16/L512 by 61.25% (FP16) and 65.01% (INT8); all 8,064 tested greedy tokens agree. Latency effects vary. Do not pool these values with Phase 7.
- Phase 11 shows answer-position sensitivity in both precisions. It is a quality-evaluation caveat and future research opportunity, not a hardware result.

See [full final analysis](docs/phase13_final_analysis.md), [matched CSV](analysis/scaling_comparison.csv) and [Phase 12 audit](docs/phase12_audit_and_extension_figures.md).

## Reproduce the experiments or report

1. Clone this repository and open the numbered notebooks in [notebooks/](notebooks/) in Google Colab. Select a T4 GPU, mount Google Drive, and use the project folder under MyDrive/LLM-Inference-Optimization.
2. Run Phase 2 first: capture environment, GPU diagnostics, pinned model revision, fixed workload and smoke checks. Follow each notebook's setup and recorded dependency instructions. Use the same saved workload and model revision across matched conditions.
3. Run Phase 3 (FP16 baseline), Phase 4 (INT8), Phase 5 (FP16 batching), Phase 6 (INT8 batching), then Phase 7 scaling/quality, in order. Preserve numbered run/attempt folders; do not overwrite completed evidence. Phase 10/11 notebooks are extensions.
4. For existing results, no GPU rerun is required. Use the archived CSVs and profiling tables. Analysis and plotting scripts are in [analysis/](analysis/). To regenerate the final academic PDF from the repository root on CPU, install pandas, numpy, matplotlib and reportlab; the script uses DejaVu fonts under /usr/share/fonts/truetype/dejavu (Linux).

```bash
python -m pip install pandas numpy matplotlib reportlab
python reports/build_final_report.py
```

Output: output/pdf/YZM513_Project2_Final_Report.pdf. The report generator uses archived evidence, not a fresh benchmark. 

## Evidence and workflow

| Phase | Purpose and evidence |
|---|---|
| 0–2 | Proposal, theoretical design, environment, workload and smoke tests; benchmarks/02_setup/ |
| 3–6 | Separate baseline and intervention runs; benchmarks/03_fp16_baseline/, 04_int8_quantisation/, 05_fp16_batching/, 06_int8_batching/ |
| 7–8 | [Matched scaling results](docs/phase7_scaling_results.md); completed run_02/timed_attempts/attempt_01; analysis/scaling_comparison.csv |
| 9 | [Profiling](docs/phase9_profiling_analysis.md); separate diagnostic runs |
| 10 | [Selective logits](docs/phase10_selective_logits_results.md); benchmarks/10_selective_logits/run_01/ |
| 11 | [Answer position](docs/phase11_position_bias_results.md); benchmarks/11_answer_position_bias/run_01/ |
| 12 | [Timing audit and extension figures](docs/phase12_audit_and_extension_figures.md) |
| 13 | [Final analysis, limitations and future work](docs/phase13_final_analysis.md) |
| 14 | README, development log and [academic report generator](reports/build_final_report.py) |

Large raw files, profiler traces, original workload and run metadata are retained in the [project Drive archive](https://drive.google.com/drive/folders/1ug3e2KKFk4UHc9mtRJRHjCE6znNTOyhZ). Individual phase notes identify archived results. The [development log](https://docs.google.com/document/d/1VBhxLDa079emW40FpDaw6zRjabPOeye714h-g2qmBwo/edit) records experiment decisions, checks and unfinished attempts. The Phase 8 log records a subsequent Phase 7 raw audit (930 timing rows, 2,400 memberships, 1,000 quality predictions); Phase 12 records 1,260 Phase 10 timing rows, 630 pairs and 3,240 checks with zero mismatches. Per-input Phase 10 correctness JSON was not individually re-audited. Incomplete attempts are retained for provenance, not pooled into matched estimates.

## Limitations and future work

A single small model, T4, software stack and synthetic fixed-length workload limit generalizability. Timing excludes request queueing, tokenization, transfers and networking. P95 at large batch sizes has small sample support; accuracy on 100 restricted-choice questions is not an equivalence test. Peak allocated memory is not total VRAM; sampled GPU utilization is not SM occupancy. Profiling suggests overhead mechanisms but does not establish causal bottlenecks. Future work: larger models/GPUs, alternative kernels, continuous batching, more randomized repeat trials, hardware counters, longer contexts and broader position-balanced quality tests.
