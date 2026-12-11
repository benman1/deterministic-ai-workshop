# Probe 41: the anchor ladder (2026-12-09)

Question: is an embedding model with anchor texts the simplest decision model, and how much does each step up (prototype, logistic head) add?
Setup: frozen bge-small, Meridian, 200 test messages, k labeled messages per route drawn from distinct scenarios, 5 seeds (same draw rule as notebook 02). Script: probe.py, log: run.log, numbers: results.json. Runtime 8 s on a laptop CPU (embeddings cached).

| k per route | nearest anchor (max cosine) | mean of top 3 | mean-vector prototype | logistic head |
|---|---|---|---|---|
| 1 | 47.9% | 47.9% | 47.9% | 54.1% |
| 3 | 55.2% | 61.2% | 70.5% | 73.5% |
| 8 | 66.4% | 75.9% | 87.8% | 90.2% |
| 16 | 78.4% | 86.7% | 93.3% | 95.7% |

Means over 5 seeds, accuracy on 200 messages. Ranges per cell are in run.log. Check: prototype 87.8% and head 90.2% at k=8 reproduce notebook 02 (87.3% and 90.0%). Description-only zero-shot, notebook 02: 59.0% (118 of 200).
Limits: one synthetic English dataset with 5 variants per scenario, 5 seeds, no intervals beyond the seed range, no multilingual rows. Prototype and head ranges overlap at k=8 (84.5 to 90.0 against 86.0 to 93.5).

## Probe 41b: learning curve and why nearest-anchor is weak (probe2.py, run2.log, results2.json)
Anchors per route 1, 3, 8, 16, 20 (the most any route has, 20 scenarios; the row is labeled k=32 in the log) and all 100 (800 messages). Scenario ids repeat across routes: each route has 20 training scenarios of 5 variants, and the 40 test (scenario, route) pairs are not in training.
Accuracy, mean of 5 draws (one run for all 800): nearest 47.9, 55.2, 66.4, 78.4, 77.8, 81.5; average 47.9, 70.5, 87.8, 93.3, 95.1, 95.0; logistic head 54.1, 73.5, 90.2, 95.7, 95.5, 97.0.
Why nearest is weak (k=8, seed 0): it is wrong on 70 of 200, the average on 21; in 54 messages nearest is wrong and the average right. The best same-route anchor has mean cosine 0.769 and the best other-route anchor 0.748 (gap 0.021); the own-route average has 0.818 against 0.781 for the best other route (gap 0.037). The largest nearest-anchor confusions are rebooking read as refund (9), refund as cancellation (8), cancellation as refund (7) and payment dispute as refund (7): routes that share vocabulary.

## Probe 41c: examples where nearest is wrong and the average right (probe3.py, run3.log; 2026-12-10)
k=8 per route, seed 0 (the draw of probe2.py). Nearest example wrong on 70 of 200, average wrong on 21; nearest wrong and average right on 54, nearest right and average wrong on 5 (exact McNemar p = 1.9e-11). In 67% of the nearest-example errors the winning wrong example beat the right route's best example by less than 0.03 cosine (median 0.02). The examples in run3.log show a message matched to a training message of another route that shares its destination or trip (a rebooking request about the Tromso northern-lights tour matched to a refund claim about the same tour, 0.799 against 0.719; averages 0.785 against 0.735). Limits: one draw for the examples, synthetic English messages; the "shares a destination" reading comes from the printed examples, not from a count over all 70 errors.
