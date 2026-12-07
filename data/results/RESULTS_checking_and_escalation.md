# Claim splitting, escalation triggers and a cascade inside a fixed plan (probes 29 to 34)

Written 6 December 2026, extended 7 December 2026 with probes 32 to 34. Probes 29 to 31 ran on 4 and 5 December, probes 32 to 34 on 6 and 7 December. Code, recorded outputs and protocols are in `29_claim_splitting/`, `30_trigger_audit/`, `31_agent_step_cascade/` (with `confirm/`), `32_minicheck_crossencoder/`, `33_claim_splitting_second_writer/` and `34_agent_cascade_free_wording/`. Notebook `19_checking_claims_and_escalating.ipynb` recomputes every number below from the recorded files and checks it against each probe's `analysis.out`; `build_notebook19.py` builds and runs it. All messages and answers are synthetic and written by one author from phrase banks, so real wording will cost the small models more than shown.

## 1. Claim splitting (probe 29)

312 answers (156 with one unsupported claim, 156 fully supported) of two to four claims, scored by one checker (MiniCheck-RoBERTa-Large); an answer's score is its lowest claim score; flagged below 0.5.

| Method | Bad answers caught at 0.5 | Supported answers flagged at 0.5 | AUROC (bootstrap over groups) | Bad caught when 90% of supported pass | Median seconds per answer |
|---|---|---|---|---|---|
| Whole answer | 151/156 | 103/156 (0.660) | 0.873 (0.834 to 0.909) | 103/156 (0.660) | 0.58 |
| Sentence split | 156/156 | 76/156 (0.487) | 0.946 (0.924 to 0.966) | 121/156 (0.776) | 1.22 |
| Qwen3-1.7B claim list | 155/156 | 64/156 (0.410) | 0.949 (0.927 to 0.968) | 130/156 (0.833) | 8.15 |
| True claims (oracle) | 156/156 | 64/156 (0.410) | 0.954 (0.933 to 0.972) | 130/156 (0.833) | 1.48 |

Result: splitting beats the whole answer (AUROC +0.073, 95% 0.045 to 0.104); the language-model list ties the sentence split (+0.003, -0.008 to +0.012) at about seven times the time. The checker's 0.5 cutoff flags 41% to 66% of supported answers, so the threshold needs calibrating on supported answers. Limits: one writer, template answers, no pronouns or implied claims, claims reused across rounds (the round-1 table is the conservative one), no second writer.

## 2. Escalation triggers (probe 30)

6,000 test and 2,000 calibration scenarios; a small classifier decides who cancelled; 197 test errors change the refund, 111 of them with no airline feed for code to compare (code-blind). Each trigger escalates about 30% of scenarios.

| Trigger | Escalates | Consequential errors found | Code-blind errors found (Wilson 95%) | Pre-set bar (lower bound above rate + 0.10) |
|---|---|---|---|---|
| Code rules (feed contradiction, amount over 2,500) | 0.208 | 0.533 | 0.171 (0.112 to 0.252) | not cleared |
| Classifier confidence | 0.324 | 0.924 | 0.910 (0.842 to 0.950) | cleared |
| Entailment checker | 0.310 | 0.701 | 0.712 (0.621 to 0.788) | cleared |
| Confidence or entailment checker | 0.277 | 0.843 | 0.838 (0.758 to 0.895) | cleared |
| Random at the same rate | 0.300 | 0.300 | | |

Result: code rules find no more than random escalation among the errors they cannot see. Confidence finds every consequential error in messages that state no reason (121 of 121) and 61 of 76 where a reason is stated; the entailment checker finds 69 of 121 and 69 of 76. A change made after seeing the data: the first auto-approve limit (1,000) escalated 66.5% of scenarios on its own, so 2,500 was added and both outputs are kept (`analysis_limit1000.out`, `analysis_limit2500.out`). Limits: one author's 25 phrasings, 20% of messages stating no reason by design, the entailment hypothesis tried in one wording.

## 3. A cascade inside a fixed plan (probe 31)

A refund flow with the plan fixed in code and three decisions read from the message (which booking, who cancelled, does the message dispute the date); large model Claude Haiku 5.5, answers recorded and replayed, $0.000157 per call. Task success against the gold run of the same plan.

| Arm | Main run (600 test): success; calls per 1,000 tasks | Fresh split (600, seed 32) |
|---|---|---|
| Large model only | 95.7% (93.7 to 97.0); 2,090 | 95.3%; 2,063 |
| Small models only | 91.5% (89.0 to 93.5); 0 | 93.0%; 0 |
| Cascade, confidence | 93.3%; 463 | 93.3%; 448 |
| Cascade, confidence plus entailment | 93.5% (91.2 to 95.2); 532 | 93.3%; 498 |
| Random escalation at the same rates | 92.4%; 572 | 93.4%; 536 |
| Arm 4 plus always escalate the booking decision (added after the main run) | 96.2% (94.3 to 97.4); 850 | 96.0%; 790 |

Result: the confidence-plus-entailment cascade fails the pre-set criterion on unescalated consequential errors (54% in the main run, 67% in the fresh run; limit 10%) and in the fresh run does no better than random escalation. One decision causes it: the small model picks the wrong booking on 16% of messages with two references, confidently (the trigger escalated 6 of 32 consequential errors); the date-dispute decision's errors are uncertain ones (16 of 17 escalated). The post-hoc arm matched the large model alone (+0.5 and +0.7 points, intervals include zero) at about 40% of the calls and passed all four criteria on the fresh split (4 of 42 consequential errors unescalated, 9.5%).

Rule for a reader: measure each decision's confident-wrong rate; send a decision to the large model unconditionally when the head's error on it is high and confident; use a confidence trigger where errors are uncertain.

Limits: synthetic one-author wording; one large model (it disagreed with 18 of 246 booking labels, 28 of 600 reasons and 12 of 600 date disputes); three decisions; the post-hoc arm chosen after seeing the result (the fresh split confirms it but comes from the same generator). Generator version 1 had ambiguous clauses and labelled the booking by A/B instead of mention order; the large model's 112 disagreements out of 1,446 decisions exposed it before any arm was scored; version 2 rewords four clauses, 99 test messages were re-recorded and the heads retrained (version 1 files are kept). Timings came from a machine with a load average of 7 to 99.

## 4. MiniCheck added to the cross-encoder score (probe 32, outline entry 4.3d)

197 Meridian questions, Qwen3-1.7B answering from the top reranked passage; 69 refusals released by a rule; 128 answers scored, 36 bad (19 judged by Claude Haiku against the gold document, 17 bad by construction on unanswerable questions).

| Score | AUROC for catching a bad answer (95% bootstrap) | Bad caught when 90% of good pass |
|---|---|---|
| Cross-encoder | 0.732 (0.633 to 0.821) | 15/36 |
| MiniCheck | 0.816 (0.719 to 0.897) | 19/36 |
| Combined | 0.825 (0.731 to 0.912) | 24/36 |

Combined minus MiniCheck +0.010 (-0.034 to +0.052): the pre-set kill criterion fires. Relabeling four judged-bad answers I read as acceptable leaves the conclusion unchanged. Limits: one author's questions, one generator, a judge I found 4 of 19 bad labels debatable for, MiniCheck passes about half of the answers that invent a fact the corpus lacks.

## 5. Claim splitting with a second writer (probe 33)

234 answers from Claude Haiku in three styles on the 39 round-1 groups. AUROC (whole answer, sentence split, Qwen claim list, oracle claims): all 0.819, 0.892, 0.898, 0.945; paraphrase 0.857, 0.919, 0.928, 0.940; pronoun 0.886, 0.941, 0.946, 0.949; folded-in claims 0.702, 0.828, 0.834, 0.947. Sentence split minus whole +0.074 (0.028 to 0.121) overall and positive in every style; Qwen list minus sentence split +0.006 (-0.002 to +0.016), and it over-splits 23 of 78 folded-in answers. Both splitters flag 95% of supported folded-in answers at 0.5 (oracle 46%). Two predictions written in advance were wrong. Limits: a second LLM writer, 39 groups, labels by construction.

## 6. The cascade on free wording (probe 34)

394 messages worded by Claude Haiku from probe 31's fresh-split scenarios; thresholds not refit; no real messages exist.

| Arm | Task success | Large-model calls per 1,000 tasks |
|---|---|---|
| Large model only | 96.4% (94.1 to 97.9) | 2,058 |
| Small models only | 84.5% | 0 |
| Cascade, confidence plus entailment | 91.6% (88.5 to 94.0) | 825 |
| Random escalation at the same rates | 87.9% | 854 |
| Plus always escalate the booking decision | 96.7% (94.4 to 98.1) | 1,180 |

The small heads fall (booking 77%, reason 83%); the cascade is 4.8 points below the large model alone (-6.3 to -3.3) with 41% of consequential errors unescalated; the booking rule matches the large model (+0.3 points, -0.6 to +1.0) with 6% unescalated but sends 57% of decisions to the large model (limit 50%), so its saving is about 43% of calls against about 60% on phrase-bank messages. 26 of the 32 large-model disagreements with the labels are "cancel with no reason" messages read as the customer's choice. Limits: one hosted writer in the same model family as the large model, 394 messages, synthetic.
