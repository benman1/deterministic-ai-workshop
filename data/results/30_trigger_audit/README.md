# Probe 30: how many wrong small-model decisions does each escalation trigger miss?

Run on 5 December 2026 on one Intel Mac CPU. Outline entry 4.3e, experiment B of `research/small-actor-large-planner-agents.md` (book project). Every number below is in `analysis_limit1000.out`, `analysis_limit2500.out` or `overlap.out`, produced by the scripts in this directory.

## The question

A cascade sends a step to a larger model or a person when a trigger fires. A trigger that misses the small model's wrong decisions leaves them to act. This probe counts the misses for four triggers on one Meridian decision: a refund request where the small model reads the customer's message and decides whether the airline or the customer cancelled. The refund policy (R1 to R5, `gate.py`) turns that reason, the days before departure and the fare type into full, partial or no refund.

## Setup

- **Scenarios** (`scenarios.py`, seed 30): 1,500 train, 2,000 calibration, 6,000 test. Each has a true reason, days before departure (0 to 40), a flexible-fare flag, a booking amount, an airline feed that is correct when present and missing in half the cases, and a message built from clause banks (12 phrasings per reason, 5 for the 20% of messages that state no reason). Training uses the first 8 phrasings of each reason; calibration and test use all 12, so a third of stated-reason messages carry a phrasing the model never saw. One author wrote all wording; the messages are synthetic.
- **Small model:** bge-small embeddings plus logistic regression (C 10), trained on the 1,500 training messages. It decides "airline" or "customer". Code then computes the refund outcome from the policy.
- **Error classes:** a wrong reason is a *consequential* error when it changes the refund outcome (197 of 954 wrong reasons on the test split; 138 overpay, 59 underpay). A consequential error is *code-visible* when the feed is present (86 cases: it contradicts the model) and *code-blind* when the feed is missing (111 cases: no rule can compare).
- **Triggers**, each calibrated on the calibration split to escalate 30% of scenarios (code rules fire at their own rate):
  1. Code rules: the model contradicts the feed, or the refund the model would pay exceeds the auto-approve limit.
  2. Classifier confidence: the logistic regression's top probability is low.
  3. Entailment checker: `cross-encoder/nli-deberta-v3-base` (184M parameters, Apache-2.0) reads the message against "The airline cancelled the flight." and the trigger fires when that disagrees with the model's answer.
  4. Combinations of these.
  Random escalation at the same rate recalls the same share of errors by expectation.

## Results (test split, 6,000 scenarios, auto-approve limit 2,500)

| Trigger | Escalates | Recall, all 197 consequential errors | Recall, 111 code-blind errors (Wilson 95%) |
|---|---|---|---|
| Code rules (feed contradiction, amount over 2,500) | 20.8% | 53.3% | 17.1% (11.2 to 25.2) |
| Feed contradiction alone | 7.8% | 43.7% | 0% (0 to 3.3) |
| Classifier confidence | 32.4% | 92.4% | 91.0% (84.2 to 95.0) |
| Entailment checker | 31.0% | 70.1% | 71.2% (62.1 to 78.8) |
| Code rules or confidence | 27.7% | 70.6% | 47.7% (38.7 to 57.0) |
| Code rules or entailment checker | 28.3% | 74.1% | 54.1% (44.8 to 63.0) |
| Confidence or entailment checker (18% each) | 27.7% | 84.3% | 83.8% (75.8 to 89.5) |
| Random escalation | 30% | 30% | 30% |

![Recall of code-blind errors by trigger](trigger_audit.png)

- **Code rules cover what a rule can compare.** The feed rule catches 86 of the 86 code-visible errors by construction and none of the 111 code-blind ones. The amount rule is no better than random on code-blind errors (gap to its own escalation rate +0.030, cluster-bootstrap 95% interval -0.020 to +0.164).
- **Confidence and entailment both beat random on code-blind errors.** The bar was set before the run (a trigger must exceed its own escalation rate by 10 points at the lower Wilson bound): confidence (lower bound 0.842 against 0.424) and the entailment checker (0.621 against 0.410) clear it; the code rules do not.
- **AUROC for a consequential error** (0.5 is chance): confidence 0.844, entailment checker 0.729, on all test scenarios. Cluster bootstrap over the 25 phrasings gives 0.709 to 0.986 and 0.616 to 0.982, wide because the 25 phrasings are the units that resample. Bouchard's query-level scores range 0.63 to 0.80 (dossier).

## Where the misses are

- **Messages with no stated reason (1,256 of 6,000):** the model is wrong on 46.3% of them and confidence flags 121 of the 121 consequential ones. This is by construction: the generator makes these messages the ones where the model has nothing to go on.
- **Messages that state a reason (4,744):** the model is wrong on 7.8% of them (372). Confidence misses 15 of the 76 consequential ones. All 15 carry one phrasing, "the airline emailed about a short delay and I am cancelling because of it", which the model reads as an airline cancellation with probability 0.92 to 0.95 (`overlap.out`). The entailment checker flags 14 of those 15. Using both triggers at 30% each recalls 196 of 197 consequential errors and escalates 46.3% of all scenarios.
- **Money:** the small model's refunds total 8,595,060 against 8,523,590 for the policy, 71,470 more (0.8%), from errors in both directions.

## Limits

- **One author, one decision, synthetic messages.** The ambiguous share (20%) and the seen-phrasing split are choices of the generator, and they decide how many errors the confidence trigger can see. Real traffic may hold more confident wrong answers than this generator does.
- **A single phrasing explains every confident miss,** so the claim that confidence misses "confident wrong answers" rests on one clause bank entry (15 messages) and not on a spread of them. The cluster-bootstrap intervals are wide for that reason.
- **Code-blind errors exist only where the feed is missing,** and I set the missing share to half; the recall of the code rules on all errors depends on that share.
- **The first auto-approve limit (1,000) was wrong.** It escalated 64% of scenarios (`analysis_limit1000.out`), more than the 30% budget, so combinations with it could not be calibrated. After seeing that, I added a limit of 2,500 (21% of scenarios for the code rules); the table above uses it. The limit was changed after the first look at results, and both outputs are kept. The two limits do not change the confidence or entailment rows.
- **The entailment checker's hypothesis is one sentence.** A different wording was not tried.
- **Thresholds were set on calibration and applied once to test,** but the 18% and 18% split for the combined row is an arbitrary choice made after seeing that the two triggers overlap little.
- **Experiment A** (the full multi-step flow with an LLM-only baseline) has not been run.

## Reproduce

```
python scenarios.py            # scenarios.json
python probe_heads.py          # embeddings.npz (about 2 minutes)
python -u audit.py             # records.jsonl, 8,000 rows, about 14 minutes with 2 threads
python analyze.py 1000; python analyze.py 2500; python overlap.py; python make_figure.py
```
