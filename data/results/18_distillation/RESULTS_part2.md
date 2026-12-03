# Notebook 18, part 2: running record of results

Run: `exp_enc_full.py` on a 4-core CPU server (no GPU, no VNNI), 2 December 2026. Student bge-small-en-v1.5 (33M), teacher bge-base-en-v1.5 (110M). Banking77 test set, 3,080 messages. One seed (0) per arm; fixed settings lr 1e-4, head lr 3e-3, batch 32, max length 48, 8 epochs on 2,000 messages and 3 epochs on the 7,503-message pool. Settings were chosen once on the gold arm with a 500-message monitoring slice. Files: `enc_<arm>.json`, `enc_logits_<arm>.npy`, `enc_full.log`.

## All arms finished

| Arm | Trained on | Accuracy [Wilson 95%] | Macro-F1 | ECE | Train min | Peak RSS MB |
|---|---|---|---|---|---|---|
| gold | 2,000 gold labels | 0.887 [0.876, 0.898] | 0.887 | 0.019 | 10.8 | 2,000 |
| haiku | smaller LLM's labels, same 2,000 | 0.797 [0.783, 0.811] | 0.789 | 0.121 | 10.8 | 2,040 |
| larger_llm | larger LLM's labels, same 2,000 (unmapped labels dropped) | 0.846 [0.833, 0.858] | 0.842 | 0.079 | 10.4 | 2,040 |
| teacher | bge-base on 2,000 gold labels | 0.903 [0.892, 0.913] | 0.903 | 0.050 | 33.6 | 3,914 |
| soft | bge-small on the teacher's soft labels (T=2) for 7,503 pool messages, no human labels | 0.893 [0.881, 0.903] | 0.892 | 0.052 | 13.7 | 3,914 |
| hard | bge-small on the teacher's argmax labels for the same pool | 0.894 [0.883, 0.905] | 0.894 | 0.033 | 13.8 | 3,914 |

Monitoring-slice accuracy per epoch (500 messages, training-side check): gold 0.474, 0.786, 0.856, 0.868, 0.890, 0.886, 0.886, 0.882; haiku 0.380, 0.696, 0.804, 0.790, 0.812, 0.806, 0.804, 0.804; larger_llm 0.452, 0.740, 0.814, 0.840, 0.840, 0.840, 0.846, 0.846; teacher 0.590, 0.856, 0.886, 0.858, 0.882, 0.900, 0.898, 0.902.

Teacher on the 7,503 pool messages: 0.895 accuracy against their hidden gold labels; 128 s to label (17.0 ms each).

Exact McNemar tests on the same 3,080 messages (only first right / only second right, p):
- gold vs haiku: 371 / 94, p = 5.8e-40
- gold vs larger_llm: 221 / 93, p = 3.6e-13
- larger_llm vs haiku: 221 / 72, p = 9.0e-19
- teacher vs gold: 130 / 81, p = 9.1e-4

Reading: a student inherits its labeler's accuracy (0.797 vs the smaller model's 0.799 on the sample; 0.846 vs the larger model's 0.865) and its poor calibration (ECE 0.121 and 0.079 against 0.019 for gold). Fine-tuning the whole encoder (0.887 on gold) does not beat the frozen-embedding logistic regression from part 1 (0.895 at 2,000); the intervals overlap. The bge-base teacher beats the bge-small student on the same gold labels (0.903 vs 0.887, p = 9e-4).

More McNemar tests (only first right / only second right, p):
- soft vs gold: 112 / 96, p = 0.30 (no difference)
- hard vs gold: 117 / 96, p = 0.17 (no difference)
- soft vs hard: 56 / 61, p = 0.71 (no difference)
- teacher vs soft: 81 / 48, p = 0.0046
- soft vs haiku: 385 / 92, p = 1e-43

Reading: a student trained only on the bge-base teacher's labels for messages it had never seen with a human label (soft 0.893, hard 0.894) matches the student trained on the 2,000 gold labels (0.887) and stays below its teacher (0.903). Soft labels give no accuracy gain over hard labels here (p = 0.71); hard labels were better calibrated (ECE 0.033 vs 0.052). The student gained its extra data from the teacher's pool labels (pool accuracy 0.895), so it gets up to the level of the gold student, not past the teacher.

## int8 serving (ONNX Runtime 4 threads, dynamic int8; `enc_int8_<arm>.json`, `enc_int8.log`)
Server load average during the run was 2.4 to 3.2 (shared box, other users), so latencies are indicative.

| Student | fp32 acc [Wilson] | int8 acc [Wilson] | int8 minus fp32 | McNemar only fp32 / only int8, p | same label | file MB | batch-1 median ms (p95) | batch-32 msg/s |
|---|---|---|---|---|---|---|---|---|
| gold | 0.887 [0.876, 0.898] | 0.880 [0.868, 0.891] | -0.0075 | 57 / 34, p = 0.021 | 95.7% | 134 to 34 | 6.6 (10.1) to 5.1 (8.0) | 209 to 283 |
| soft | 0.893 [0.881, 0.903] | 0.888 [0.877, 0.899] | -0.0042 | 35 / 22, p = 0.111 | 97.1% | 134 to 34 | 7.2 (12.1) to 5.1 (7.9) | 210 to 288 |

int8 costs 0.4 to 0.8 points, four times smaller files, 1.3 to 1.4 times the throughput and 22 to 29% lower batch-1 latency. The gold student's loss is detectable (p = 0.021); the soft student's is not (p = 0.111).

## Pending
Cost table; notebook cells in `18_distillation_and_self_training.ipynb` (script `build_part2_notebook18.py`).

## Limits
One seed. English only. bge-base teacher (bge-large did not fit the server disk). CPU server without VNNI. Hyperparameters tuned once on the gold arm and reused, which favors it slightly.

## Extra seeds (student seed varies; teacher and pool labels fixed), interim
- gold_seed1: 0.890 [0.878, 0.900], ECE 0.018, 12.9 min (seed 0: 0.887, ECE 0.019)

## Extra seeds, final (student seed 0, 1, 2; the teacher and its pool labels are the seed-0 run, so this varies the student only)

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | ECE mean |
|---|---|---|---|---|---|
| gold (2,000 gold labels) | 0.887 | 0.890 | 0.888 | 0.888 | 0.019 |
| soft (teacher soft labels, 7,503 pool messages) | 0.893 | 0.898 | 0.896 | 0.896 | 0.049 |
| hard (teacher argmax labels, same pool) | 0.894 | 0.894 | 0.894 | 0.894 | 0.034 |

Per-seed soft vs gold on the same test messages (only soft right / only gold right, exact McNemar): seed 0 112 / 96, p = 0.30; seed 1 106 / 79, p = 0.056; seed 2 106 / 81, p = 0.079. Each seed's p exceeds 0.05, but all three point the same way (soft ahead by 0.5 to 0.8 points), so the single-seed "no difference" reading is weaker than it looked: the soft arm is 0.8 points ahead of gold on the three-seed mean, and the three tests are not independent (same teacher, same test set). Seed spread is 0.3 to 0.5 points within an arm; the soft-minus-gold gap is about 0.8, about twice that spread, from one teacher.

## Quantization-aware training (gold student, 3 more epochs on the same 2,000 messages, lr 2e-5, head 3e-4; one seed; `enc_qat_*.json`)

| Arm | fp32 acc | int8 acc | int8 minus fp32 | McNemar only-fp32 / only-int8, p | same label |
|---|---|---|---|---|---|
| reference: gold student, no extra epochs | 0.887 | 0.880 | -0.0075 | 57 / 34, p = 0.021 | 95.7% |
| ctrl: 3 more fp32 epochs | 0.885 [0.874, 0.896] | 0.881 [0.870, 0.892] | -0.0039 | 53 / 41, p = 0.256 | 95.7% |
| qat: 3 more epochs, int8 rounding of weights and inputs | 0.885 [0.874, 0.896] | 0.881 [0.870, 0.892] | -0.0039 | 51 / 39, p = 0.246 | 95.9% |

QAT and control end at the same accuracy (fp32 logits differ, max abs 1.0, so they are different models). Int8 accuracy did not move from the reference (0.880 to 0.881); the smaller gap comes from a lower fp32 score. QAT in this form buys nothing measurable here. PyTorch's simulated-int8 forward scored 0.886. Limits: one seed, hand-written fake quantization that approximates ONNX Runtime's dynamic int8, three epochs only.
