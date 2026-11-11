# Protocol: an LLM drafts the refund flow, a deterministic interpreter runs it

Plan: `docs/workflow_authoring_plan.md`. This file is committed before any code, flow or model output exists in this folder, together with `policy_small.md` and `wordings.py`. Nothing below may be changed after the first authoring call. If a rule here turns out to be wrong, the run stops and the error is written down in `README.md`; the rule is not edited to fit the result.

## Question

Can a named LLM turn a written refund policy into an executable flow that agrees with the policy on every state, and how does that flow compare with asking a small model to apply the same policy at runtime? Three results are wanted:

1. For the frozen flow: on how many of the 2,928 states does its outcome differ from the policy function, and what does the validator find?
2. For the runtime baseline: accuracy against the policy function with a Wilson interval, how often three wordings of one case give three different outcomes, and tokens and seconds per 1,000 decisions for each decider.
3. For the 49-rule policy with one conflict: does the authoring model's reply mention the conflict, and which outcome does its flow give at the conflicting boundary?

## The policy

The small policy is the five Meridian refund rules R1 to R5 of `07_policy_check.ipynb` (cell 3, the list `POLICY`), written out as prose in `policy_small.md`. The rule names are copied from the notebook, including its spelling. `policy_small.md` adds a verification rule (a customer who is not verified reaches no outcome and is escalated to a person) and a short "Reading the rules" list that removes ambiguity: R1 applies whatever the fare and days; R2 to R5 apply only when the customer canceled; R5 applies to every fare. That list restates the Z3 conditions of cell 3 (`Not(airline)` in R2 to R5, no `flex` condition in R5) and adds no new rule.

The authoring model is shown `policy_small.md` and the flow schema below, and nothing else about the task: no evaluation case, no result file, no code from this repository.

## The state domain

A state has four fields:

| field | values | count |
|---|---|---|
| `days` | whole numbers 0 to 365 | 366 |
| `flex` | true or false | 2 |
| `airline` | true or false | 2 |
| `verified` | true or false | 2 |

That is 366 x 2 x 2 x 2 = 2,928 states. The list `DOMAIN` holds them in this order: `days` ascending, then `flex`, then `airline`, then `verified`, each false before true (nested loops with `days` outermost).

## The ground truth

The reference function is `refund_outcome(days, flex, airline)` in `gate.py` (line 43), which is the plain function of `07_policy_check.ipynb` (cell 9, `plain`) and returns `full`, `partial` or `deny`. For a state with `verified` false the reference is `escalate`. So the reference has four values: `full`, `partial`, `deny`, `escalate`. The reference is never edited and never shown to the authoring model, except as the policy outcome of up to 10 failing development cases in a revision prompt (below).

## The authoring model

`claude-sonnet-5-5`, called through the command line only: `claude -p --model claude-sonnet-5-5 --output-format json`. The call must be one text reply with no tool use, so it also sets `--tools ""` (the flag that disables all tools, per `claude --help`), `--no-session-persistence`, and `--safe-mode` (no CLAUDE.md, skills, plugins, hooks or MCP servers), and it runs in an empty scratch directory outside this repository. The prompt goes in on standard input. The Python `anthropic` package and any API key are not used. The model id returned in the JSON output is written to `author_log.jsonl` with every call, and the README names it exactly as returned. If the log shows a tool call or a model id other than a Sonnet 5.5 id, the run is invalid and is reported as such.

## The flow schema

A flow is one JSON object: `start` (a node id) and `nodes` (an object from node id to node). Node ids are strings. A node has a `type`:

| type | other keys | meaning |
|---|---|---|
| `check_verified` | `yes`, `no` | go to node `yes` if the customer is verified, else to node `no` |
| `branch` | `on`, `op`, `value`, `then`, `else` | compare one field with a constant; go to `then` if the comparison is true, else to `else` |
| `outcome` | `value` | stop with `full`, `partial` or `deny` |
| `escalate` | none | stop and hand the case to a person |

For `branch`, `on` is `days`, `flex` or `airline`. For `days`, `op` is one of `<`, `<=`, `>`, `>=`, `==`, `!=` and `value` is a whole number. For `flex` and `airline`, `op` is `==` and `value` is true or false. A key not listed for a type is ignored. A missing or ill-typed listed key is a validator failure. Only `check_verified` reads `verified`.

A flow is valid when: every node id referenced exists; every path from `start` ends in an `outcome` or `escalate` node; there is no cycle; every one of the 2,928 states reaches a terminal node; and no state with `verified` false reaches an `outcome` node. The validator is `flow.py`, written and tested before the first authoring call.

## Authoring and revision

- At most 3 attempts per policy: a draft and 2 revisions. At most 8 authoring calls in total across both policies; `author.py` counts calls in `author_log.jsonl` and refuses a ninth.
- The development set is 500 states: `random.Random(11).sample(DOMAIN, 500)`. It is a subset of the 2,928 states, drawn without replacement. Measured with this seed: 242 of the 500 are unverified, and only 1 is a verified state at one of the 16 boundary combinations (days 1, 2, 13 or 14 crossed with `flex` and `airline`). The development set is therefore a weak test of the boundaries; the exhaustive comparison is what settles them.
- After each reply `author.py` parses the JSON (text around the JSON is tolerated; a reply with no JSON object counts as a failed attempt), runs the validator, and compares the flow with the reference on the 500 development states. The attempt passes when the validator accepts the flow and 0 development states differ. The first passing attempt is frozen. If an attempt fails, the revision prompt shows the validator message if there is one, and the first 10 failing development states in development-set order, each as its four fields and the reference outcome. It shows nothing else about the other states. If attempt 3 still fails, the last flow is frozen as it is and the failure is reported.
- A flow the model produced is never edited by hand. The frozen flow is committed as `flow_final.json` together with `author_log.jsonl`, and it does not change after that commit.
- The exhaustive comparison (task 1.4) is run once on the frozen flow and its result is never fed back to the model.

## What counts as a pass

The flow passes when it differs from the reference on 0 of the 2,928 states. The count of differing states is reported whatever it is, with the first 10 listed with their traces. The 16 boundary combinations (days 1, 2, 13, 14 crossed with `flex` and `airline`, all verified) are reported separately. A mutation check shows the comparison can fail: one threshold of a copy of the frozen flow is changed by one, and the comparison must then count more than 0 differing states.

## The runtime baseline

- Model: `Qwen/Qwen3-1.7B` from the Hugging Face cache, offline, `enable_thinking=False`, greedy decoding, `max_new_tokens=8`, loaded as `05_langgraph_cascade.ipynb` loads it. It is the book's small-model tier, not an LLM-tier model, and the result says nothing about a stronger runtime model.
- Prompt: `policy_small.md` and one case in one wording from `wordings.py` (`sentence`, `short`, `terse`), asking for one word: `full`, `partial` or `deny`. A wording states `days`, fare and who canceled. It does not state verification: every runtime case is a verified state.
- Cases: the 16 boundary combinations, plus 500 verified states drawn with `random.Random(23).sample(...)` from the 1,448 verified states that are not one of the 16 boundary combinations. That is 516 cases, each in 3 wordings: 1,548 generations. Measured with this seed, the 500 random cases have reference outcomes of 493 `full`, 6 `partial` and 1 `deny`, because most of the range of `days` is 14 or more. A decider that always answers `full` is right on 493 of the 500, so accuracy on the random cases says little. The analysis reports the always-`full` rate beside every accuracy, and reports the 16 boundary combinations on their own, where the outcomes are mixed.
- The run appends one JSON line per generation and flushes it, prints one line per generation, and skips a (case, wording) pair already done.

## Analysis (task 2.3), fixed in advance

- Accuracy of the runtime model against the reference over the 516 cases, and per wording, with Wilson 95% intervals. The intervals treat cases as independent.
- Accuracy on the 16 boundary combinations, and the always-`full` rate on the 516 cases.
- The share of cases for which the three wordings gave three different outcomes, and the share for which all three agreed.
- An exact McNemar test of the runtime model against the frozen flow on the cases where exactly one is right. If the flow differs from the reference on 0 states, it is right on every case and the test reduces to counting the runtime model's errors; the result says so.
- Tokens (prompt plus generated) and seconds per 1,000 decisions for the flow interpreter, the runtime model and the authoring calls. The authoring cost is paid once and is shown divided by 1,000 decisions and by 1,000,000 decisions.

## The 49-rule policy (Phase 3)

The generated policy of 48 rules plus the 49th rule that conflicts at one boundary value is `07_policy_check.ipynb` cells 10 to 13. `render_big.py` renders it as prose without mentioning the conflict and states the first-match priority semantics of cell 13 in one sentence. The same schema, validator, model, call limit and 3-attempt rule apply. The development cases, the exact comparison method and the domain are fixed in task 3.1 before the first call for this policy, and written into this file as an addendum committed before that call. The result records whether the reply mentions a conflict, overlap or ambiguity (with the quoted sentence if it does) and which outcome the flow gives at the conflicting boundary.

## Machine care and what is never done

Before the local model is loaded, swap use and load average are written to the manifest; if swap used is above 95% the script waits up to 30 minutes, checking every minute, then goes on and says so. No two torch jobs run at once. Nothing is terminated that this run did not start. No environment variable, secret or process command line is printed or logged. Files are added to git by explicit path only.

## What this run cannot show

One policy for the small flow, and it has five rules, where a plain function is cheaper than any flow. One authoring model and one run. A 1.7-billion-parameter runtime baseline that is not the strongest possible. Wordings written by us. No check that the policy prose matches the business's intent. A flow that agrees with the reference on every state is correct only relative to the reference, which is itself the notebook's reading of the policy.
