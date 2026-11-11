# Workflow authoring: a language model drafts the refund flow, a program runs it

Results of `docs/workflow_authoring_plan.md`. The code, logs and the commit of every file are listed in `data/results/25_workflow_authoring/README.md`. The question was whether a named LLM can turn a written refund policy into an executable flow that agrees with the policy, and how that flow compares with asking a small model to apply the policy at runtime.

## Short answer

**Result 1 is in. The flow that `claude-sonnet-5-5` wrote on its first attempt gives the same outcome as the policy function on all 2928 states of the refund domain (0 of 2928 differ).** Results 2 and 3 are not in: the plan's own stop rule ended the run after a 9-generation probe, so the comparison with a runtime model (result 2) and the test with a conflicting 49-rule policy (result 3) have no result. The only figures for the local runtime model are the probe's timings. Result 4 adds a second runtime baseline, free hosted models asked to apply the same policy to the same cases, and has its own figures.

Terms used below:

* **Policy function:** the plain Python function `refund_outcome` in `gate.py`. It encodes the five Meridian refund rules of `07_policy_check.ipynb` and is the answer key.
* **State:** one combination of days before departure (0 to 365), flexible fare (yes or no), airline canceled (yes or no) and customer verified (yes or no). That gives 366 x 2 x 2 x 2 = 2928 states, the whole domain.
* **Flow:** a small JSON graph of yes/no checks that ends in an outcome (`full`, `partial` or `deny`) or in `escalate`, which hands the case to a person. A customer who is not verified is escalated and never reaches an outcome. A program with no model in it, the interpreter, walks the graph.
* **Validator:** a program that checks a flow's structure without running it: every referenced node exists, every path ends, there is no cycle, and every state reaches a final node.

## What was run

| Item | Setting |
|---|---|
| Policy | R1 to R5, written as prose in `policy_small.md`: airline canceled gives `full`; flexible fare 2 or more days out gives `full`; standard fare 14 or more days out gives `full`; standard fare 2 to 13 days out gives `partial` (half); under 2 days out with the customer canceling gives `deny` |
| Authoring model | `claude-sonnet-5-5`, called with `claude -p --model claude-sonnet-5-5 --output-format json --tools "" --no-session-persistence --safe-mode` in an empty scratch directory: one text reply, no tool use |
| Authoring loop | at most 3 attempts (a draft and 2 revisions); a revision shows the model up to 10 failing cases out of 500 development states drawn with seed 11; at most 8 calls in total |
| Evaluation | the interpreter on every one of the 2928 states, run once after the flow was frozen and committed |
| Runtime baseline | `Qwen/Qwen3-1.7B` from the local cache, offline, no thinking, greedy decoding, at most 8 new tokens, 2 CPU threads; the policy and one case in one of three wordings in the prompt |

Commits: the protocol, policy prose and wordings are in `25b6adc`; the interpreter and validator in `4c13d79`; the frozen flow, `author.py` and the authoring log in `bde9273`; the exhaustive check and `flow_results.json` in `0a440cf`; the runtime script in `9934268`; the probe result in `fe40986`; the stop in `fd183c2`. The README lists the last commit of every file.

## Result 1: the flow agrees with the policy on every state

| Quantity | Value | Source |
|---|---|---|
| Model id returned by the tool | `claude-sonnet-5-5` | `author_log.jsonl` |
| Calls used, of 8 allowed | 1 | `author_log.jsonl` |
| Attempts used, of 3 allowed | 1 (the draft passed) | `author_log.jsonl` |
| States that reach a final node | 2928 of 2928 | `flow_results.json`, `validator` |
| Unverified states that reach an outcome | 0 | `flow_results.json`, `validator` |
| Development states where the flow differs | 0 of 500 | `author_log.jsonl` |
| All states where the flow differs | 0 of 2928 | `flow_results.json` |
| Boundary combinations where the flow differs (days 1, 2, 13 and 14 crossed with flexible fare and airline canceled) | 0 of 16 | `flow_results.json`, `boundary` |
| Frozen flow, SHA-256 (a fingerprint of the file's contents) | `e01c20e2710a1447d1f1a6cef431c65e89b0bcf41d3157eda95b1f7035e83c15` | `flow_results.json` |

The check is exact because it covers every state, so there is no sampling error to put an interval on.

**A mutation check shows the comparison can fail.** A comparison that never finds a difference would also report 0, so the check changes one number in a copy of the flow and counts again. Moving the node `d14` (the test "14 or more days") from 14 to 13 gives 1 differing state: 13 days out, standard fare, customer canceled, where the policy says `partial` and the copy says `full`. The four threshold moves tried give these counts of differing states out of 2928, from `mutations_tried`:

| Moved line | Moved to | Differing states, of 2928 | Differing states among the 500 development states |
|---|---|---|---|
| `d14`, 14 days | 13 | 1 | 0 |
| `d14`, 14 days | 15 | 1 | 1 |
| `d2`, 2 days | 1 | 2 | 0 |
| `d2`, 2 days | 3 | 2 | 0 |

The last column is not in a result file. It was recomputed while writing this summary with the command in the README. It shows why the plan checks every state: a wrong boundary that affects 1 of 2928 states shows up in at most 1 of 500 random development cases, so the authoring loop, which only sees development cases, could pass a flow with an off-by-one error. Here the draft had none, and only the check on every state could say so.

**Cost of the authoring call, paid once:** 5.1 s of wall time, 272 generated tokens, and an input of 2 uncached tokens plus 1648 written to the prompt cache and 1635 read from it, which the tool priced at $0.0094795 (`author_log.jsonl`). The interpreter runs a decision with no model: about 0.02 s per 1000 decisions (four timings of 58560 decisions each gave 0.0135 s to 0.0205 s, on a machine at load average 27; measured while writing this summary, command in the README).

## Result 2: no comparison with a runtime model

The plan wanted the runtime model's accuracy against the policy function on 516 cases in 3 wordings (1548 generations), how often three wordings of one case give three different outcomes, and the cost per 1000 decisions of each decider. Task 2.3 (`analyze.py` and `results.json`) is marked `[~]` in the plan and was not done, because task 2.2 stopped the run. `STOP.md` holds the reason.

The probe ran 9 generations (3 cases in 3 wordings) and projected the full run. All figures come from `runtime_probe.json`.

| Quantity | Value |
|---|---|
| Seconds per generation, mean | 44.332 |
| Seconds per generation, median | 43.145 |
| Seconds per generation, fastest | 33.364 |
| Seconds per generation, slowest (the first one, which includes warm-up) | 66.724 |
| Projected minutes for 1548 generations, at the mean | 1143.8 (19.1 hours) |
| Projected minutes at the fastest generation | 860.8 |
| Limit in the plan | 240 minutes, which allows 9.302 s per generation |
| Machine at the start | load average 15.43, 24.65, 25.47 over 1, 5 and 15 minutes (a 4-core machine); swap, the disk space used as extra memory, 2399.75 of 4096 MB used |
| Replies | 9 of 9 were `full`; 0 invalid; 3 of 9 equal the policy function |

The projection is 4.8 times the limit. The busy machine does not explain it: even the fastest generation, 33.364 s, is 3.6 times the 9.302 s that the limit allows. Model loading (38.8 s) is not in these seconds. Every prompt held 429 to 444 tokens and every reply 2 tokens, so the other 1539 generations should take about as long.

**The nine replies are not an accuracy result.** They cover 3 cases at one day count (1 day out). Six of the nine are cases where the policy says `deny` and the model said `full`. The three that match are the airline-canceled cases, where `full` is correct and where a decider that answers `full` to everything would also match.

**Per 1000 decisions, the three deciders compare as follows.** This is a timing from the probe, not the planned analysis. The first two rows ran on a local CPU with other work running; the third is the wall time of a call to a hosted model.

| Decider | Model tokens per decision | Time per 1000 decisions |
|---|---|---|
| Flow interpreter | 0 | about 0.02 s |
| Qwen3-1.7B, probe | 437 prompt, 2 generated | 44332 s (44.332 s x 1000, 12.3 hours) |
| Authoring call | 272 generated, paid once | 5.1 s once, 0.0051 s spread over 1000 decisions |

The runtime baseline is the book's small-model tier, not an LLM-tier model. The probe says nothing about how a hosted model would do when asked to apply the policy at runtime. Result 4 below runs free hosted models for that. A named, paid API model is still not run, and that is the first open decision below.

## Result 3: no result for the 49-rule policy

Task 3.1 (render the 49-rule policy, have the model write a flow, check whether its reply mentions the conflict, and compare the flow with the notebook's outcome function) is marked `[~]` in the plan. The stop rule of task 2.2 dropped it together with 2.3. It does not need the local model, because it calls `claude -p`, so it was dropped by the rule and not because it is blocked. Whether an LLM notices a conflict in a policy or silently picks a side has no result: `policy_big.md`, `render_big.py`, `flow_big_final.json` and `big_results.json` do not exist.

## Result 4: free hosted models applying the policy at runtime

Plan: `docs/openrouter_baseline_plan.md`. Result 2 has no comparison with a runtime model beyond a 9-generation probe of a local small model. This result adds a different runtime baseline: free models served by OpenRouter, asked to apply the same policy (`policy_small.md`) to the same cases in the same three wordings, with the same prompt and the same reply parser as the local script. The 16 boundary cases and the first 150 of the 500 random cases give 166 cases, and 3 wordings each give 498 (case, wording) pairs. Each case started on the next model of the list in turn, and a call moved on to the next model when a model failed to give a usable answer. A reply is usable when it holds exactly one of `full`, `partial` or `deny` (an empty reply is retried once with more room, and then its last word is read); a model that answers in prose with none of them, or with two, fails that call and the call moves on, which counts against that model and not against the pool.

The code is `openrouter_client.py` and `openrouter_run.py`. `openrouter_analyze.py` computes the figures below from `openrouter_outputs.jsonl`, `openrouter_log.jsonl` and `openrouter_models.json`, writes them to `openrouter_results.json`, and fills the block between the two comment markers from that JSON, so a number in the block is the JSON's own text. Edit nothing inside the block; run `.venv/bin/python data/results/25_workflow_authoring/openrouter_analyze.py` to rewrite it.

<!-- BEGIN GENERATED by openrouter_analyze.py: edit nothing between these markers, rerun the script -->

498 of 498 pairs (166 cases in 3 wordings) were answered, 498 of them with the policy function's outcome, and 0 pairs ended as a recorded failure. This is a pool of 9 different models, not one model: of the 12 free models listed on 2026-11-11, 9 gave answers, between 6 and 70 pairs each.

| Quantity | Value | Key in `openrouter_results.json` |
|---|---|---|
| Pairs complete, of the plan's | 498 of 498 | `pairs.complete`, `pairs.expected` |
| Pairs answered / recorded failures | 498 / 0 | `pairs.answered`, `pairs.recorded_failures` |
| Boundary pairs / random pairs | 48 / 450 | `pairs.boundary`, `pairs.random` |
| Pairs matching the policy function | 498 | `pool.correct` |
| Requests sent | 558 | `pool.requests` |
| Requests that were not OK (rate) | 60 (0.1075) | `pool.requests_not_ok`, `pool.request_not_ok_rate` |
| Not-OK requests by reason | empty 37, http_error 4, provider_error 3, rate_limited 16 | `pool.not_ok_by_reason` |
| Accepted replies that were the bare word | 498 of 498 | `pool.ok_replies_bare_word`, `pool.ok_requests` |
| Moves to another model (rotations) | 24 | `pool.rotations` |
| Pairs that needed a move | 20 | `pool.pairs_with_rotation` |
| Models put on the bench | `google/gemma-4-26b-a4b-it:free`, `google/gemma-4-31b-it:free`, `thinkingmachines/inkling-2-small:free`, `liquid/lfm-3-1.7b:free`, `dots-studio/dots-3-note-preview:free` | `pool.benched_models` |
| Cases whose wordings went to different models | 5 | `pool.cases_split_across_models` |
| Tokens per 1,000 decisions, all models | 942546.2 | `pool.tokens_per_1000_decisions` |
| Of those, prompt / completion | 468823.3 / 473722.9 | `pool.prompt_tokens_per_1000_decisions`, `pool.completion_tokens_per_1000_decisions` |
| First / last request, UTC | 2026-11-11T05:57:44.022Z / 2026-11-11T06:57:19.592Z | `window_utc` |

Accuracy against the policy function, with the Wilson 95% interval, the 48 boundary pairs and the agreement of the three wordings of a case (same outcome in all three, right or wrong; counted only for cases that one model answered in all three wordings):

| Model | n | Correct | Accuracy | Wilson 95% | Boundary correct of n | Cases answered in 3 wordings | Same outcome | Agreement |
|---|---|---|---|---|---|---|---|---|
| `liquid/lfm-2.5-2.6b:free` | 70 | 70 | 1.0 | 0.948 to 1.0 | 11 of 11 | 21 | 21 | 1.0 |
| `cohere/north-mini-code:free` | 66 | 66 | 1.0 | 0.945 to 1.0 | 6 of 6 | 22 | 22 | 1.0 |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | 63 | 63 | 1.0 | 0.9425 to 1.0 | 7 of 7 | 20 | 20 | 1.0 |
| `nvidia/nemotron-3.5-lightning:free` | 63 | 63 | 1.0 | 0.9425 to 1.0 | 3 of 3 | 21 | 21 | 1.0 |
| `recursive/flint-v1.0:free` | 63 | 63 | 1.0 | 0.9425 to 1.0 | 3 of 3 | 21 | 21 | 1.0 |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | 60 | 60 | 1.0 | 0.9398 to 1.0 | 3 of 3 | 20 | 20 | 1.0 |
| `nvidia/nemotron-3.5-super-vl:free` | 60 | 60 | 1.0 | 0.9398 to 1.0 | 3 of 3 | 20 | 20 | 1.0 |
| `dots-studio/dots-3-note-preview:free` | 47 | 47 | 1.0 | 0.9244 to 1.0 | 6 of 6 | 15 | 15 | 1.0 |
| `liquid/lfm-3-1.7b:free` | 6 | 6 | 1.0 | 0.6097 to 1.0 | 6 of 6 | 1 | 1 | 1.0 |
| **Pool of 9 different models, not one model** | 498 | 498 | 1.0 | 0.9923 to 1.0 | 48 of 48 | 166 | 166 | 1.0 |

What it took to get those answers, by model asked (a call is one pair; a call fails for a model when it does not answer it, after the one retry of an empty reply):

| Model | Calls asked | Calls failed | Requests | Not OK | Not-OK reasons | Benched | Tokens per 1,000 decisions |
|---|---|---|---|---|---|---|---|
| `liquid/lfm-2.5-2.6b:free` | 71 | 1 | 76 | 6 | empty 5, rate_limited 1 | no | 1146914.3 |
| `cohere/north-mini-code:free` | 66 | 0 | 66 | 0 | none | no | 913181.8 |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | 63 | 0 | 63 | 0 | none | no | 606587.3 |
| `nvidia/nemotron-3.5-lightning:free` | 63 | 0 | 88 | 25 | empty 25 | no | 1915254.0 |
| `recursive/flint-v1.0:free` | 63 | 0 | 63 | 0 | none | no | 525301.6 |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | 60 | 0 | 60 | 0 | none | no | 633000.0 |
| `nvidia/nemotron-3.5-super-vl:free` | 60 | 0 | 60 | 0 | none | no | 691816.7 |
| `dots-studio/dots-3-note-preview:free` | 51 | 4 | 51 | 4 | http_error 1, provider_error 3 | yes | 773383.0 |
| `liquid/lfm-3-1.7b:free` | 10 | 4 | 16 | 10 | empty 7, rate_limited 3 | yes | 3504333.3 |
| `google/gemma-4-26b-a4b-it:free` | 6 | 6 | 6 | 6 | rate_limited 6 | yes | n/a |
| `google/gemma-4-31b-it:free` | 6 | 6 | 6 | 6 | rate_limited 6 | yes | n/a |
| `thinkingmachines/inkling-2-small:free` | 3 | 3 | 3 | 3 | http_error 3 | yes | n/a |

<!-- END GENERATED by openrouter_analyze.py -->

**What the figures show.** On these 166 cases, each model that answered gave the policy function's outcome every time it answered, and no model gave different outcomes to the three wordings of a case. The last row of the second table is a count over nine different models, so it is not the accuracy of any one model. Depending on free models cost something the authored flow does not: some requests were not OK, calls moved to another model, some models were benched, and some listed models never gave an answer (the rows with n/a in the last table). The flow interpreter uses no model tokens per decision after one authoring call (Result 1); the last column of the last table is what a free model used per 1,000 decisions, with the hidden reasoning of a reasoning model counted in the completion tokens.

**What they do not show.**

* **Free models change or disappear.** The list is what OpenRouter returned on the day of the run (`openrouter_models.json` keeps it). A later run lists other models, and some of these may be gone, renamed, rate-limited or priced. The result describes these models on that day, and nothing promises a free model will answer the same way next month.
* **The pool is not one model.** Which model answered a pair depended on the case's place in the list and on which models had failed before it. The pooled row would change with the rotation.
* **Per-model n is small.** The models answered between a handful and a few dozen pairs each (the first table gives the range). A model that is right every time at this n could still be wrong on several percent of cases, which is what the lower end of the Wilson interval says. These data cannot tell an always-right model from one that is wrong on a few percent of states, and the authored flow's check, which covers every state, does not have that limit (0 of 2928 differ).
* **An easy task.** The policy is five short rules and the cases are verified customers only; the unverified states, which the flow escalates, were not asked of the models. The 49-rule policy (Result 3) is not run, so nothing here says what a model does when rules conflict.
* **A lenient parser.** The local script's parser accepts a reply that holds exactly one outcome word anywhere in it, so "not full" would be read as `full`. The row "Accepted replies that were the bare word" counts how many accepted replies were the word alone; here every one was, so the leniency decided no answer in this run.
* **Free-tier requests may be logged by the providers.** Prompts sent to free models can be stored and used by the companies that serve them. The cases are synthetic (states of a made-up refund policy with no personal data), and each prompt held the policy text and one rendered case, so nothing private was sent.

## What the results show and what they do not

Result 1 shows that, for this policy, one call to this model produced a flow that agrees with the policy function on every state, and that the comparison is able to fail. It does not show more than that:

* **One policy with five rules.** For five rules, the policy function is a few lines of Python and is cheaper than any flow. The plan meant the 49-rule policy to test the idea at a size where authoring might pay off, and that test was not run.
* **One authoring model and one run.** A second call could give a different flow, so the rate at which drafts pass is not measured.
* **Prose without ambiguity.** `policy_small.md` ends with a "Reading the rules" list that settles the points a reader could argue about, such as "2+ days out" meaning 2 days or more. The model was not tested on ambiguous prose.
* **Correct only relative to the policy function.** The policy function is the notebook's reading of the policy. There is no check that the prose matches the business's intent.
* **The runtime baseline is a 1.7-billion-parameter model.** It was never run beyond 9 generations, and its wordings written by us (a sentence, a short form and a terse form) were never used to measure agreement.

## Open decisions

These change the plan, so they are the author's decisions.

1. **Reopen the runtime baseline.** The options in `STOP.md` are a faster setting that reaches 9.3 s per generation or less, fewer cases (`--limit 100` would take about 221.7 minutes at the mean), or a longer limit than 240 minutes. A strong runtime baseline, a named API model applying the policy per case, would also answer what the vendors' claim is about; it needs an API budget and the `anthropic` package. Result 4 ran free hosted models at no spend, which answers part of this; a named, paid model is still not run.
2. **Bring back task 3.1.** Change `[~]` to `[ ]` in the plan. It costs up to 7 more authoring calls, which is what remains of the 8 allowed.
3. **Repeat the authoring with a second author model.** This measures how much the result depends on who wrote the flow. The plan puts the cost at up to 8 more calls, so the cap of 8 in total would have to be raised.

## Numbers checked against the files

Each of these was found by grep in the result file named, and appears in this summary exactly as the file writes it. `.venv/bin/python -m pytest -q test_workflow_authoring.py` repeats the check on every run.

| Number | File and key | grep result |
|---|---|---|
| 2928 | `flow_results.json`, `states` | found |
| 44.332 | `runtime_probe.json`, `seconds_per_generation.mean` | found |
| 1143.8 | `runtime_probe.json`, `projected_minutes` | found |
| 860.8 | `runtime_probe.json`, `projected_minutes_at_fastest` | found |
| 9.302 | `runtime_probe.json`, `seconds_per_generation_allowed` | found |
| `claude-sonnet-5-5` | `author_log.jsonl`, `model_ids` | found |
| 498 | `openrouter_results.json`, `pairs.complete` | found |
| 558 | `openrouter_results.json`, `pool.requests` | found |
| 24 | `openrouter_results.json`, `pool.rotations` | found |
| 942546.2 | `openrouter_results.json`, `pool.tokens_per_1000_decisions` | found |
| 0.9923 | `openrouter_results.json`, `pool.wilson_low` | found |
