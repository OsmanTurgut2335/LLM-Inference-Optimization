# Research observations and hypotheses

## Phase 3 — FP16 baseline

- Choice A selected 42/100 times (B 29, C 15, D 14). Possible choice-position bias, not established; compare paired predictions after INT8. A separate option-permutation experiment would be needed to isolate position bias; do not tune on the held-out set.
- Mean sampled GPU activity 35.63% (84 samples). Small 0.5B model, batch 1, autoregressive decoding, host/kernel launch overhead and memory traffic are possible explanations. nvidia-smi activity is not SM occupancy or bandwidth saturation. Check batching and profiling before attributing cause.
- 128-token first pass had median 1962.45 ms vs approximately 1574–1584 ms in later passes; maximum 7594.93 ms. Retain all measurements. Warm-up and Colab resource variability are hypotheses; same-session comparison recommended for final conclusions.
- Approximately 98.2% of median latency at 256 tokens is after first token; investigate decode throughput.
- Peak allocated memory increased from 990.17 to 1105.71 MiB from 128 to 512 tokens. KV cache, logits and temporary tensors contribute; exact attribution requires further profiling.
- Synthetic token workload controls shape but does not represent natural prompts. Quality scoring is restricted next-token A–D, not general free-form quality.

## Phase 4 — planned
Compare matched FP16 and INT8 runs for latency, peak allocated memory, throughput, GPU activity, accuracy and paired answer changes. Smaller weight storage does not guarantee lower latency. Do not assume an improvement before measurement.
