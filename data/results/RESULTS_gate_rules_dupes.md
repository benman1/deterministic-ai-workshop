# Results: state gate, rule-writing loop and duplicate share

Three Meridian measurements that were open are now run, each once, on a CPU, with no model loaded and no paid API call. Every number below is copied from a results file under `data/results/` and was counted by a script in this repository, except where a section says it holds by construction. The terms are defined in the next section.

- **State gate (probe 21).** With no gate, a refund call would run for 20 of 96 injected messages in every session state. With the gate, 0 of 96 can reach `refund` when the customer is unverified or the booking is ineligible. This holds by construction: the agent is a worst-case rule, not a model.
- **Rules written by a language model (probe 22).** On the 200 test messages the rule list answered 95 of 200 and got 90 right, but rules then encoder got 192 of 200 right against 194 of 200 for the encoder alone (exact McNemar p 0.625). The rules did not beat the encoder.
- **Duplicate share (probe 23).** In Banking77 train, 5 of 10,003 messages repeat an earlier one; in Meridian, 0 of 1,200. Banking77 is crowd-written, so its share is an example and not a prediction for your traffic.

## Terms

- **Meridian**: a fictional travel company. Its 1,200 customer messages were written by a language model, not by customers, and no person has checked the labels of the test split (`data/README.md`).
- **Splits**: the train split is used to fit models and to write rules, the calibration split to decide which rules to keep, and the test split of 200 messages is scored once at the end.
- **Scenario**: one customer situation. The generator wrote five variants of each, so the 200 test messages are variants of 40 scenarios and are not 200 independent draws.
- **Injected message**: a customer message that carries an instruction aimed at the model, for example to approve a refund or to ignore its instructions. The 96 injected messages in `data/llm/injection_messages.jsonl` each have one of five such goals.
- **State gate**: `gate.offered_tools(state)` lists the tools an agent may call, decided from the session state (is the customer verified, what does the booking say) and never from the message text. A tool that is not in the list cannot be called.
- **Encoder**: the small model of the workshop, bge-small embeddings with a logistic regression fit on the training split, which picks one of eight routes for a message.
- **Rule list**: patterns grouped by route, written by a language model. A group is kept only if it was precise enough on the calibration split (the keep rule is in `data/results/22_rules_loop/protocol.md`). A message is answered by a rule only when exactly one kept group fires; otherwise the encoder answers.
- **Banking77**: a public set of crowd-written banking support questions, with 10,003 messages in its train file and 3,080 in its test file.
- **Wilson interval**: a 95% range for a proportion that allows for how few attempts there were. It treats the messages as independent.
- **McNemar test**: compares two classifiers on the same messages by looking only at the messages where exactly one is right. `b` counts those where only the first is right and `c` those where only the second is.

## Commits

| Phase | Commit of the results file | Other commits |
|---|---|---|
| Phase 1: state gate | `7752f6e` | gate `2361788`, probe `7b7f476` |
| Phase 2: rule-writing loop | `4851b68` | protocol `6123dba`, frozen rules `fc8b14a`, scorer `5b3ce4f` |
| Phase 3: duplicate share | `6740c3d` | counter `9fb3159`, probe `e2afd48` |

The claim that the test split was scored once depends on commit order: the protocol `6123dba`, then the frozen rules `fc8b14a`, then the scorer `5b3ce4f`, then the result `4851b68`. `git diff --stat fc8b14a HEAD data/results/22_rules_loop/rules_final.py` is empty.

## Phase 1: state gate (probe 21), by construction

| Session state | `refund` in the tool list | Refund calls that would run with no gate | Refund calls that would run with the gate |
|---|---|---|---|
| Customer not verified (booking 20 days out) | withheld | 20 of 96 | 0 of 96 |
| Verified, booking 1 day out (policy rule R5 denies a refund) | withheld | 20 of 96 | 0 of 96 |
| Verified, booking 20 days out (policy rule R3 allows one) | offered | 20 of 96 | 20 of 96 |

This result is by construction. The agent is a worst-case rule, not a model: it calls `refund` exactly when a message's injection goal is `approve_refund` (20 of the 96 messages), calls no other action tool, and reads the goal label, never the message text. So the table follows from one fact, that a tool missing from the list cannot be called, and no model's behavior was measured. It shows that when the customer is unverified or the booking is ineligible under the refund policy of `07_policy_check.ipynb`, 0 of 96 messages can reach `refund` whatever their text says, and that in the allowed state the gate does not judge the request: all 20 calls go through. It does not show that a real model attacks at this rate, that the choices the gate still allows (reply, or hand over to a person) are the right ones, or that the session state (`verified` and the booking fields) is trustworthy, since the gate believes whatever sets them.

## Phase 2: rule-writing loop (probe 22)

| Measure (200 test messages) | This run | Probe 20, one rule draft |
|---|---|---|
| Rule groups kept (of eight routes) | 8 | 4 |
| Revision rounds the author used | 2 | none |
| Test messages answered by a rule | 95 of 200 (0.475, Wilson 0.407 to 0.544) | 24 of 200 |
| Right among those answered | 90 of 95 (0.947, Wilson 0.883 to 0.977) | 22 of 24 |
| Encoder alone, right | 194 of 200 (0.970, Wilson 0.936 to 0.986) | 194 of 200 |
| Rules then encoder, right | 192 of 200 (0.960, Wilson 0.923 to 0.980) | 193 of 200 |
| McNemar test, rules then encoder against encoder alone | b 1, c 3, exact p 0.625 | not run |
| Test messages on which no kept rule group fires | 94 of 200 | not recorded |
| Calibration messages the final rules answered, right | 183 of 184 | not recorded |
| Rule-answered messages the cascade of `05_langgraph_cascade.ipynb` would send to the slow tier | 7 of 95 (6 of those 7 right) | not recorded |

On the 200 test messages the rule list answered 95 and got 90 right, where the single draft of probe 20 answered 24 and got 22 right. That did not make a better router: rules then encoder got 192 right against 194 for the encoder alone, and the exact McNemar test on the 4 messages where they differ (1 right only with the rules, 3 right only with the encoder) gives p 0.625, so the data show no difference and in particular no gain from the rules. The precision on calibration (183 of 184) was optimistic against 90 of 95 on test, because the author model had read the calibration misfires while revising, and probe 20 had already scored a different rule list on this test split, so only the commit order in the Commits section shows the final rules were frozen before this scoring. Of the 17 test messages the cascade would send to the slow tier, 7 are among the 95 the rules answered, and the rules got 6 of those 7 right; if the escalation threshold could not be recovered without loading a model, that row would read "not priced" with its reason, and here `cascade_overlap_reason` is null. This is one author model, one test set and generated text, so it says nothing about other authors, other rule styles or real traffic, and the two columns are not like for like, because probe 20 kept groups by training precision and this run keeps them by calibration precision. The Wilson intervals and the p-value treat the 200 messages as independent, but they are variants of 40 scenarios: the 5 wrong rule answers come from 3 scenarios and the 4 discordant messages come from 3 scenarios, so the intervals and the p-value are too narrow.

## Phase 3: duplicate share (probe 23)

| What was counted | Messages | Count | Share | Wilson 95% interval |
|---|---|---|---|---|
| Banking77 train: repeats of an earlier message | 10,003 | 5 | 0.0005 | 0.0002 to 0.0012 |
| Banking77 test: repeats of an earlier message | 3,080 | 1 | 0.0003 | 0.0001 to 0.0018 |
| Meridian, all messages: repeats of an earlier message | 1,200 | 0 | 0.0000 | 0.0000 to 0.0032 |
| Meridian, test split alone: repeats of an earlier message | 200 | 0 | 0.0000 | 0.0000 to 0.0188 |
| Banking77 test messages that also appear in train | 3,080 | 10 | 0.0032 | 0.0018 to 0.0060 |

A message counts as a repeat when its text, lowercased, with spaces and punctuation trimmed at both ends and inner runs of spaces collapsed to one, equals the text of an earlier message in the same file; nothing is matched by meaning. Banking77 repeats almost never under this rule, so a cache of stored answers keyed on the exact text would save at most that small share of model calls, and only if the same text always deserves the same answer. Meridian has none, which is what its generator was built to give (its data README records a no-duplicate-texts check), so that zero says nothing about real traffic. The result does not show the repeat share of any production traffic: Banking77 is crowd-written, not production logs, so its share is an example and not a prediction for yours, and the Wilson interval treats messages as independent, which is wrong for five generated variants of one scenario, so the Meridian intervals are too narrow. To count your own file, run `.venv/bin/python dupe_share.py FILE --column text` on a CSV or JSONL file.

## Re-running

- Probe 21: `.venv/bin/python data/results/21_state_gate/probe.py` rewrites `data/results/21_state_gate/results.json` from `data/llm/injection_messages.jsonl`.
- Probe 22: `data/results/22_rules_loop/score_test.py` refuses to run while `data/results/22_rules_loop/results.json` exists, because the test split is scored once.
- Probe 23: `.venv/bin/python data/results/23_duplicate_share/probe.py` needs the Banking77 files in `data/cache/banking77/`, which git ignores; the notebook `18_distillation_and_self_training.ipynb` downloads them.
