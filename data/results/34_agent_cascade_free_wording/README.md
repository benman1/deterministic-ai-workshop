# Probe 34: probe 31's cascade on messages worded by a second writer (6 December 2026)

Question: probe 31's rule "always send the booking decision to the large model" was found after seeing the result and confirmed only on the same phrase-bank generator. Does it hold on free wording? The protocol (`PROTOCOL.md`) was written before any message was written. No real customer messages exist in this project; these are still synthetic messages, from a second writer (Claude Haiku) instead of phrase banks.

## What was run
- `write_messages.py`: Haiku writes each message from the scenario specification (booking references in a given order, which to refund, reason class, whether the date is wrong, one of seven voices). 400 scenarios (the first 400 of probe 31's fresh seed-32 test split); 394 passed the reference-order check, 6 were dropped.
- `prepare.py`, `small.py`: the same small tier as probe 31 (bge-small, logistic regression per decision, seed-31 training split, thresholds from probe 31's calibration split, nothing refit).
- `llm_record.py`: Claude Haiku answers each decision (942 answers, none unparsed). `label_review.md`: I read the 32 disagreements with the gold labels before scoring; no label changed.
- `analyze.py` -> `analysis.out`: probe 31's arms and criteria on the new messages, bootstrap clustered by voice.

## Result (394 messages)
| Arm | Task success (Wilson 95%) | Large-model calls per 1,000 tasks |
|---|---|---|
| Large model only | 96.4% (94.1 to 97.9) | 2,058 |
| Small models only | 84.5% (80.6 to 87.8) | 0 |
| Cascade, confidence | 91.6% (88.5 to 94.0) | 784 |
| Cascade, confidence plus entailment | 91.6% (88.5 to 94.0) | 825 |
| Random escalation at the same rates | 87.9% | 854 |
| Arm 4 plus always escalate the booking decision | 96.7% (94.4 to 98.1) | 1,180 |

- The small heads lose accuracy on free wording: booking 77.3% right (probe 31: about 85%), reason 83.0% (about 94%), date dispute 96.4% (about 96%).
- The confidence trigger still misses the booking errors: 4 of 26 consequential errors escalated. On reasons it now catches almost all (25 of 27) because the heads are unsure on unfamiliar wording; its escalation rate rose from about 25% to 40% of decisions.
- Arm 6 matches the large model alone (+0.3 points, bootstrap -0.6 to +1.0; 3 against 4 discordant scenarios) and leaves 4 of 64 consequential errors unescalated (6.2%, limit 10%). Its calls are 57% of the large model's (criterion (d), limit 60%, not fired), but criterion (b) fires: the large model handles 57% of read decisions, above the 50% limit.
- The unmodified cascade (arm 4) fails criteria (a) and (c): 4.8 points below the large model alone (-6.3 to -3.3), with 41% of consequential errors unescalated.

## What it says
The rule holds on accuracy and on missed errors. It does not hold on cost as written: with heads that are less certain on unfamiliar wording, the saving drops from about 60% of the large model's calls (probe 31) to about 43%, and the pre-set 50% share limit is crossed. The rule's value is as a safe default; the saving depends on how well the small heads know the wording.

## Limits
Synthetic messages from one hosted writer in the same model family as the large model that answers them, which may make the large model's reading easier than a real customer's. The `reason` label has an ambiguity free wording exposes: 26 of the 32 large-model disagreements are messages that ask to cancel without a reason (gold `not_stated`) and that the large model reads as the customer's choice. 394 messages, three decisions, no follow-up dialogue. The large model answered at $0.000170 per call. No real customer messages were tested.
