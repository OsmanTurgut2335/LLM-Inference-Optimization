# Phase 7 — Scaling and quality results

Completed run: `07_scaling/run_02/timed_attempts/attempt_01`. All 30 conditions completed, 930 timed batch rows recorded in status summaries, 2400 request evaluations, no OOM; ten 100-question quality evaluations. Run 01 has 16 completed conditions and no completion marker; retained separately, excluded from main comparisons. Raw per-condition files and original metadata remain on [Drive](https://drive.google.com/drive/folders/1MLx4vJI_hF9yPYOSljRpWLXcL1c5osgH). GitHub contains original aggregate CSVs, status and completion marker, nvidia-smi. Status and summary counts verified; individual raw rows not independently audited in this pass.

## Matched same-session results, 256 input tokens

| Precision | Batch | Decode tok/s | TTFT ms | Median latency ms | P95 latency ms | Peak allocated MiB | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
|FP16|1|39.560|28.939|1620.698|2122.936|1028.08|59%|
|FP16|2|79.560|29.810|1613.800|2126.076|1105.71|59%|
|FP16|4|155.670|48.837|1667.167|2103.210|1260.97|60%|
|FP16|8|307.869|116.724|1752.965|2202.645|1571.98|59%|
|FP16|16|566.417|239.798|2018.136|2329.794|2193.52|59%|
|INT8|1|8.019|139.886|8015.680|8402.768|688.14|58%|
|INT8|2|15.017|159.471|8564.690|8894.842|765.77|58%|
|INT8|4|29.275|202.675|8820.462|9040.315|921.04|56%|
|INT8|8|58.820|284.654|8859.152|9073.392|1232.07|58%|
|INT8|16|113.545|437.773|9310.033|9402.358|1853.62|59%|

FP16 B16 vs B1: 14.32x decode throughput, 24.5% higher latency. INT8 B16 vs B1: 14.16x decode throughput, 16.2% higher latency. INT8 ~340 MiB absolute allocated-memory saving across batches at 256 tokens, relative saving decreases from 33.1% to 15.5%. FP16 remains approximately 5x faster than INT8 at equal batch size. Across all tested conditions the largest decode throughput is FP16 B16 L512 (631.095 tok/s); highest total output throughput is FP16 B16 L128 (529.497 tok/s). Prefill TTFT grows with batch and prompt length: FP16 B16 115.925/239.798/504.592 ms for lengths 128/256/512. Largest median peak allocated memory 3434.80 MiB (FP16 B16 L512); T4 reports 15360 MiB capacity; no saturation or OOM observed up to B16. Batch 16 has only five timed batches per length; tail estimates are descriptive, not robust. Same session reduces session confounding but fixed FP16-then-INT8 order leaves time/order effects. Scaling uses first 16 inputs per length rather than 32, so do not pool with earlier experiments. Accuracy ranges FP16 59–60%, INT8 56–59%; no monotonic batch-related degradation established. No utilization trace in this stage, no proof of memory bandwidth saturation. Synthetic inputs, fixed output length, no queueing or transfer, restricted ARC scoring. Next: verify metadata, consolidate raw evidence and generate figures.
