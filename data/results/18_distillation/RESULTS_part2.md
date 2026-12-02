# Notebook 18, part 2: running record of results

Run: `exp_enc_full.py` on a 4-core CPU server (no GPU, no VNNI), 2 December 2026. Student bge-small-en-v1.5 (33M), teacher bge-base-en-v1.5 (110M). Banking77 test set, 3,080 messages. One seed (0) per arm; fixed settings lr 1e-4, head lr 3e-3, batch 32, max length 48, 8 epochs on 2,000 messages and 3 epochs on the 7,503-message pool. Settings were chosen once on the gold arm with a 500-message monitoring slice. Files: `enc_<arm>.json`, `enc_logits_<arm>.npy`, `enc_full.log`.

## Finished arms (status at the time of writing: soft and hard still training)

| Arm | Trained on | Accuracy [Wilson 95%] | Macro-F1 | ECE | Train min | Peak RSS MB |
|---|---|---|---|---|---|---|
| gold | 2,000 gold labels | 0.887 [0.876, 0.898] | 0.887 | 0.019 | 10.8 | 2,000 |
| haiku | smaller LLM's labels, same 2,000 | 0.797 [0.783, 0.811] | 0.789 | 0.121 | 10.8 | 2,040 |
| larger_llm | larger LLM's labels, same 2,000 (unmapped labels dropped) | 0.846 [0.833, 0.858] | 0.842 | 0.079 | 10.4 | 2,040 |
| teacher | bge-base on 2,000 gold labels | 0.903 [0.892, 0.913] | 0.903 | 0.050 | 33.6 | 3,914 |

Monitoring-slice accuracy per epoch (500 messages, training-side check): gold 0.474, 0.786, 0.856, 0.868, 0.890, 0.886, 0.886, 0.882; haiku 0.380, 0.696, 0.804, 0.790, 0.812, 0.806, 0.804, 0.804; larger_llm 0.452, 0.740, 0.814, 0.840, 0.840, 0.840, 0.846, 0.846; teacher 0.590, 0.856, 0.886, 0.858, 0.882, 0.900, 0.898, 0.902.

Teacher on the 7,503 pool messages: 0.895 accuracy against their hidden gold labels; 128 s to label (17.0 ms each).

Exact McNemar tests on the same 3,080 messages (only first right / only second right, p):
- gold vs haiku: 371 / 94, p = 5.8e-40
- gold vs larger_llm: 221 / 93, p = 3.6e-13
- larger_llm vs haiku: 221 / 72, p = 9.0e-19
- teacher vs gold: 130 / 81, p = 9.1e-4

Reading: a student inherits its labeler's accuracy (0.797 vs the smaller model's 0.799 on the sample; 0.846 vs the larger model's 0.865) and its poor calibration (ECE 0.121 and 0.079 against 0.019 for gold). Fine-tuning the whole encoder (0.887 on gold) does not beat the frozen-embedding logistic regression from part 1 (0.895 at 2,000); the intervals overlap. The bge-base teacher beats the bge-small student on the same gold labels (0.903 vs 0.887, p = 9e-4).

Soft-label arm, partial: monitoring-slice accuracy 0.896 after epoch 2 of 3 (log line `[soft] epoch 2/3`), already above the gold student's 0.887 test figure. Not a test result.

## Pending
soft and hard arms; int8 serving test (`exp_enc_int8.py gold soft`); cost table; notebook cells.

## Limits
One seed. English only. bge-base teacher (bge-large did not fit the server disk). CPU server without VNNI. Hyperparameters tuned once on the gold arm and reused, which favors it slightly.
