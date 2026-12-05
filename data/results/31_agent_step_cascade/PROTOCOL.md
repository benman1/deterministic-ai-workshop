# Probe 31 protocol (experiment A), written 5 December 2026 before any arm was scored

Question: on a refund flow whose plan is fixed in code, does a cascade (small models answer the three message-reading decisions, a large model answers only the decisions a trigger sends it) match the success of a large model answering all of them, with fewer large-model calls?

Data: `flow.py`, seed 31: 1,500 train, 800 calibration, 600 test scenarios (the dossier planned 300; 600 narrows the intervals). Three decisions read the message: which of two references to refund (asked when there are two), who cancelled (airline, customer, not stated), whether the message disputes the travel date. Everything else is code (lookup, already-refunded and missing-fare-rule exits, the airline feed overriding the model's reason when present, policy R1 to R5, a human for any refund above 2,500).

Small models: bge-small embeddings with one logistic regression per decision (C 10), trained on the 1,500 training messages. Large model: Claude Haiku 5.5 through `claude -p`, one call per decision, closed label lists (`llm_record.py`), answers recorded once and replayed. The messages are synthetic; one author wrote all wording; 20% of messages state no reason by design.

Arms:
1. LLM only: the large model answers every decision the plan reads.
2. Small only: the heads answer; no escalation.
3. Cascade, confidence: per decision, escalate when the head's top probability is below the value that escalates the 25% least confident calibration rows for that decision.
4. Cascade, confidence plus entailment checker: arm 3 plus, for the reason decision, escalate when the entailment checker's disagreement score is in the top 12% of calibration rows (`cross-encoder/nli-deberta-v3-base`, hypothesis "The airline cancelled the flight.").
5. Random escalation at the same per-decision rates as arm 4 (mean over 200 draws).
The two cascade rates (25% and 12%) are the author's choice, fixed here and not tuned on test.

Metrics: task success (final outcome and amount equal the gold run of the same plan) with Wilson 95% intervals; paired exact McNemar against arm 1; difference to arm 1 with a 95% bootstrap interval clustered by the reason-phrasing id; large-model calls per 1,000 tasks (only decisions the plan actually reads under that arm's own answers); share of read decisions escalated; cost per 1,000 tasks at the cost the command line reported per call; the share of wrong small-model decisions that no trigger escalated.

Kill criteria for arm 4 (the dossier's, restated), any one of which means the cascade fails: (a) success more than 3 points below arm 1 with the upper end of the clustered interval of the difference below 0; (b) the large model handles more than 50% of read decisions; (c) more than 10% of wrong small-model decisions that change the final outcome are not escalated; (d) large-model calls per task above 60% of arm 1.
