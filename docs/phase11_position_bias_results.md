# Phase 11 – Answer position sensitivity (post-experiment extension)

Same 100 ARC-Easy questions, four cyclic rotations, original restricted next-token scoring, batch 1, FP16 and INT8. Completion marker present. Both prediction tables have 400 rows, 100 question IDs, four distinct rotations and correct positions per question. Predicted/expected original labels and correctness flags checked with no mapping errors. Cross-precision pairs matched by question ID and rotation, with identical permutations.

| Metric | FP16 | INT8 |
|---|---:|---:|
| Original accuracy | 59% | 58% |
| Rotation-average accuracy | 58.25% | 59.50% |
| Correct answer in A | 76% | 76% |
| Correct answer in B | 72% | 74% |
| Correct answer in C | 48% | 48% |
| Correct answer in D | 37% | 40% |
| Consistent answer content (questions) | 34 | 36 |
| All four correct | 30 | 31 |
| Never correct | 9 | 11 |

Predicted positions A/B/C/D: FP16 154/124/75/47; INT8 145/132/71/52. Each correct position occurs 100 times. Correct counts per question (0–4): FP16 9/25/20/16/30; INT8 11/21/18/19/31. Paired presentations: both correct 222, FP16 only 11, INT8 only 16, neither 151; same answer content 363/400.

Position sensitivity is substantial (A vs D gap 39 and 36 percentage points). Both precisions exhibit similar early-position preference. Small accuracy differences do not establish superiority or equivalence. Four cyclic rotations do not cover all 24 permutations; relative distractor order is not fully controlled. Labels and positions remain coupled. Repeated presentations of the same question are not independent. Restricted scoring is not free-form quality. No statistical significance claim.

Original raw predictions and CSV summaries archived in benchmarks/11_answer_position_bias/run_01. Source Drive folder: https://drive.google.com/drive/folders/1GZFU4eo5YFk9HYus7bwAHuLTxe9Vcbxs . Added following initial experiment review; no further GPU experiments planned.
