# Probe 31: a cascade inside a fixed plan, small models on the message-reading decisions, a large model on the rest

Run on 5 December 2026 on one Intel Mac CPU (small tier) and a hosted large model (Claude Haiku 5.5 through `claude -p`). Outline entry 4.3e, experiment A of `research/small-actor-large-planner-agents.md` (book project). Written protocol: `PROTOCOL.md` (before any arm was scored) and `confirm/PROTOCOL.md` (before the fresh split was scored). Numbers are in `analysis.out` and `confirm/analysis.out`.

## The question

A refund flow has a plan fixed in code. Three steps read the customer's message: which of two booking references to refund, who cancelled (airline, customer, not stated), and whether the message disputes the travel date. The rest is code: booking lookup (already refunded closes, a missing fare rule goes to a person), the airline feed overriding the model's reason when present, the refund policy R1 to R5 (`gate.py`), and a person for any refund above 2,500. Can small models answer the three decisions and a large model answer only the ones a trigger sends it, with the same task success as a large model answering all of them?

## Setup

- **Data** (`flow.py`, seed 31): 1,500 train, 800 calibration, 600 test scenarios. Every message is written from clause banks by one author, so the wording is synthetic and narrow. 20% of messages state no reason, 40% hold two references, 15% dispute the date.
- **Small tier:** bge-small embeddings plus one logistic regression per decision, trained on the training messages (`heads.py`). Median 62 ms per message for the embedding and 295 ms for the entailment checker, batch 1 (p95 179 and 737 ms), on a loaded machine (`timing.out`).
- **Large model:** Claude Haiku 5.5, one call per decision, closed label lists, answers recorded once and replayed (`llm_record.py`). Mean cost reported by the command line: $0.000157 per call. Median wall time per call 5.3 s in the main run and 4.3 s in the fresh run (four calls in parallel, loaded machine); one unloaded call took 2.3 s.
- **Success:** the final outcome and amount equal the gold run of the same plan.
- **Arms:** (1) the large model answers every decision the plan reads; (2) small models only; (3) cascade: escalate a decision when the head's confidence is among the 25% lowest on calibration rows; (4) arm 3 plus, for the reason decision, escalate when an entailment checker (`cross-encoder/nli-deberta-v3-base`, 184M parameters) disagrees with the head (top 12% on calibration); (5) random escalation at arm 4's rates; (6) arm 4 plus always sending the reference decision to the large model, added after the main run (post hoc, then confirmed on a fresh split).

## Results

![Success against large-model calls](agent_step_cascade.png)

Main run, 600 test scenarios:

| Arm | Success (Wilson 95%) | Large-model calls per 1,000 tasks | Large-model cost per 1,000 tasks | Difference to arm 1 (clustered bootstrap 95%) |
|---|---|---|---|---|
| 1 Large model only | 95.7% (93.7 to 97.0) | 2,090 | $0.33 | |
| 2 Small only | 91.5% (89.0 to 93.5) | 0 | $0 | -4.2 points (-7.4 to -1.5) |
| 3 Cascade, confidence | 93.3% (91.0 to 95.1) | 463 | $0.07 | -2.3 (-4.9 to -0.4) |
| 4 Cascade, confidence + entailment | 93.5% (91.2 to 95.2) | 532 | $0.08 | -2.2 (-4.5 to -0.4) |
| 5 Random escalation at arm 4's rates | 92.4% (mean of 200 draws) | 572 | | |
| 6 Post hoc: arm 4 + all reference decisions | 96.2% (94.3 to 97.4) | 850 | $0.13 | +0.5 (-0.4 to +1.3) |

Fresh test split (600 new scenarios, same train and calibration rows, same thresholds, nothing tuned):

| Arm | Success (Wilson 95%) | Large-model calls per 1,000 tasks | Difference to arm 1 (clustered bootstrap 95%) |
|---|---|---|---|
| 1 Large model only | 95.3% (93.3 to 96.8) | 2,063 | |
| 2 Small only | 93.0% (90.7 to 94.8) | 0 | -2.3 (-8.0 to +2.4) |
| 3 Cascade, confidence | 93.3% (91.0 to 95.1) | 448 | -2.0 (-5.9 to +0.9) |
| 4 Cascade, confidence + entailment | 93.3% (91.0 to 95.1) | 498 | -2.0 (-5.9 to +1.0) |
| 5 Random escalation at arm 4's rates | 93.4% (mean of 200 draws) | 536 | |
| 6 Arm 4 + all reference decisions | 96.0% (94.1 to 97.3) | 790 | +0.7 (-1.6 to +2.5) |

- **The cascade with a confidence trigger (arms 3 and 4) uses a quarter of the large-model calls and fails the protocol's miss criterion.** It is 2.0 to 2.2 points below the large model alone in both runs, and 54% (main) and 67% (fresh) of the wrong small-model decisions that change the outcome were never escalated. Arm 4 does no better than random escalation at the same rate in the fresh run (93.3% against 93.4%) and 1.1 points better in the main run.
- **The misses are in the reference decision.** The small head is wrong on 40 of 246 reads (16.3%) in the main run, 32 of them change the outcome, and the confidence trigger escalates 6 of those 32. The head cannot tell which of two valid references the customer means, and it is confident when wrong. The date-dispute head is the reverse: 16 of 17 consequential errors escalated.
- **Sending every reference decision to the large model closes the gap.** Arm 6 matches the large model alone (+0.5 and +0.7 points; both intervals include 0) with 41% and 38% of its calls (about 40% of its cost). It passes all four of the protocol's criteria in the fresh run, with 4 of 42 consequential small-model errors unescalated (9.5%, close to the 10% limit).
- **The large model is not perfect against the labels:** it answered 228 of 246 reference, 572 of 600 reason and 588 of 600 date-dispute decisions correctly in the main run.

## Limits

- **One author wrote every clause bank; messages are synthetic.** The small heads see phrasings from the same banks they train on (a third of test phrasings are held out). Real customer wording will cost them more accuracy than this shows.
- **Arm 6 is a rule chosen after seeing the miss.** The fresh split checks it with nothing retuned, but it is one more split from the same generator.
- **Version 1 of the generator had a flaw, found before any arm was scored.** The large model disagreed with my labels on 112 of 1,446 decisions, and the disagreements traced to wording I had made ambiguous (a "can you cancel this" in the no-reason bank, "I booked the wrong dates" in a reason bank, and a template that put the booking to refund second in the text while labelled by A and B) and to labelling the reference by A and B instead of by the order written. Version 2 fixes the wording and labels by mention order; 99 test messages changed and were re-recorded; the heads were retrained. Version 1's records are kept (`scenarios_v1.json`, `llm_answers_v1.jsonl`).
- **The large model is one model, called once per decision at the service's default temperature.** A different model or prompt changes the baseline.
- **The plan is simpler than the dossier's eight-state flow:** three message-reading decisions, not a multi-turn dialogue; nobody asks the customer a follow-up.
- **Timings come from a loaded machine** (load average between 7 and 99 during the runs).
- **Cost is the large model's reported per-call cost.** The small tier's cost is its CPU time and is not priced.

## Reproduce

```
python flow.py; python -u heads.py; python -u nli.py        # scenarios, small heads, entailment scores (about 3 + 12 minutes)
python -u llm_record.py                                     # 1,446 hosted-model calls (about 30 minutes, about $0.23)
python analyze.py; python timing.py; python make_figure.py
cd confirm && python prepare.py && python -u heads.py && python -u nli.py && python -u llm_record.py && python analyze.py
```
