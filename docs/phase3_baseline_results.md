# Phase 3 — FP16 baseline results

Run: 20261208T143326817553Z. Tesla T4; FP16, batch 1, 64 output tokens, 3 warm-ups per length, 5 passes. Verified 480 distinct input/repeat pairs, 160 per length.

| Prompt tokens | Median TTFT ms | Median latency ms | P95 latency ms | Median TPOT ms | Median decode tok/s | Peak allocated MiB |
|---:|---:|---:|---:|---:|---:|---:|
|128|28.550|1583.511|3621.295|24.668|40.538|990.170|
|256|28.942|1576.452|2054.350|24.562|40.712|1028.079|
|512|30.394|1563.548|2016.245|24.330|41.102|1105.708|

Quality: 59/100 on held-out ARC-Easy with restricted next-token scoring. Predicted A/B/C/D counts: 42/29/15/14. Separate utilization diagnostic: 84 samples, mean GPU activity 35.63%, median 37%, max 44%, mean power 35.99 W. These are not SM occupancy measurements. Profiler: aten::mm self CUDA 54.91%; trace is separate from main timing.

128-token first-pass median 1962.45 ms vs approximately 1574–1584 ms in passes 2–5, maximum 7594.93 ms; retain all measurements and consider same-session repeated comparisons. Cause unknown. GPU-resident timing excludes tokenization, transfers, networking and queues. The fixed-length synthetic workload and restricted choice accuracy are separate. Baseline does not prove a memory-bandwidth bottleneck. Raw CSVs and profiler summary preserved in GitHub. Full 67.6 MB trace and original run metadata and quality summary remain in Drive.

Drive run: https://drive.google.com/drive/folders/1xvJURZere844tJJI35lpiRGetjTItwI9
