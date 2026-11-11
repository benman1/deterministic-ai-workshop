# Workflow authoring: an LLM drafts the refund flow, a deterministic interpreter runs it

Source: the book's cascades chapter item 1.7 and the proposal's principle "the LLM as author, not runtime" (`/Users/ben/Dropbox/projects/deterministic_ai/DETAILED-OUTLINE.md`, `BOOK-PROPOSAL-Packt.md`). Vendors (Pega, Salesforce Agent Script, Rasa) say an LLM should help write the workflow and production should run the approved one; none publishes a comparison. Probe 22 tested the idea for routing rules only. This plan tests it for a decision flow on the Meridian refund policy. This repo keeps no issue ledger; the result files are the record. It runs after `docs/gate_real_model_plan.md` in the same chain and shares nothing with it.

## Expected benefits
1. The book can say whether a named LLM can turn a written refund policy into an executable flow that agrees with the policy on every state, found by exhaustive check and not by a sample.
   Signal: `data/results/25_workflow_authoring/results.json` holds, for the frozen flow, the number of states (of the full finite domain) where its outcome differs from the policy function, and the static findings.
2. The book can compare the authored flow with asking a small model to apply the policy at runtime, on accuracy, agreement across rewordings of the same case, and cost per 1,000 decisions.
   Signal: the same file holds the runtime model's accuracy with a Wilson interval, the share of cases on which three wordings of one case give three different outcomes, and tokens and seconds per 1,000 decisions for each decider.
3. The book can say whether an LLM given a policy that contains a conflict notices it or silently picks a side.
   Signal: the file holds, for the 49-rule policy, whether the authoring model's reply mentions the conflict and which outcome its flow gives at the conflicting boundary.

## Critical path
1. Protocol, validator and interpreter (no model). Unblocks authoring.
2. The authoring calls and the freeze commit. After the freeze nothing about the flow may change.
3. The runtime baseline run, which is the long step.
4. The analysis.

### Float
- The big-policy phase shares the validator and can be written while the runtime baseline runs, but it must not run a second torch job at the same time.

Start first: task 1.1.

## Constraints
- In scope: new files under `data/results/25_workflow_authoring/`, tests named `test_workflow_authoring.py` in the repo root, and a new file `data/results/RESULTS_workflow_authoring.md`.
- Out of scope: changes to `gate.py`, `meridian.py`, notebooks, existing result files and `RESULTS_gate_rules_dupes.md`. The Python `anthropic` package and any API key: the authoring model is called only through the command line, `claude -p --model claude-sonnet-5-5 --output-format json`, so the model is named and its reply and usage are logged; check `claude --help` for the flag that disables tools and use it, because the call must be one text reply with no tool use.
- Never do: edit a flow the model produced by hand (a flow that fails the validator goes back to the model as a revision round, within the limit in the protocol). Show the authoring model any evaluation case. Run two torch jobs at once. Print or log environment variables or secrets, or a process's command line (use `pgrep -l name` or `ps -Ao rss,comm`, never `-f`, `args` or `command`). Kill any process you did not start. Run `git add -A` or `git add .`; add explicit paths. Commit `.env`, `.DS_Store`, `.wiggumrc` or run artifacts under `docs/`. Use em-dashes or British spellings in prose.
- Use `.venv/bin/python` for every Python command.
- Spending: at most 8 authoring calls in total across both policies; the script counts them and refuses a ninth.
- Machine care: record `sysctl vm.swapusage` and the load average in the manifest before loading the local model; if swap used is above 95% wait up to 30 minutes, checking every minute, then proceed and say so. Never terminate anything.

## The shape of it
```mermaid
flowchart TD
    P["policy in prose (5 rules, then 49)"] --> A["authoring call: claude-sonnet-5-5 (NEW)"]
    D["development cases (500)"] --> R["failures shown to the author, at most 2 revisions"]
    A --> V{"validator: every path ends,<br/>no cycle, all states covered,<br/>unverified never reaches an outcome (NEW)"}
    V -- "fails" --> R
    R --> A
    V -- "passes" --> F["freeze: flow_final.json, committed"]
    F --> I["interpreter: no model, microseconds"]
    C["evaluation: every state of the domain"] --> I
    C --> Q["runtime baseline: Qwen3-1.7B, policy in the prompt, three wordings (NEW)"]
    I --> S["compare with the policy function"]
    Q --> S
```
The flow is checked on every state, so its agreement with the policy is exact. Only the small runtime model needs a sample, because it costs a generation per case.

## Phase 1: Protocol, validator, authoring
Serves: benefits 1, 3
- [x] 1.1 Write `data/results/25_workflow_authoring/protocol.md` and commit it alone before anything else is written. It states: the policy is the five Meridian refund rules R1 to R5 of `07_policy_check.ipynb` (read the notebook and `gate.py`, and write the rules out in plain prose in `policy_small.md` in the notebook's wording, with the verification rule that an unverified customer reaches no outcome); the state domain is days 0 to 365, flexible fare true or false, airline cancelled true or false, verified true or false (2,928 states); the ground truth is the existing plain function in `gate.py`; the authoring model is `claude-sonnet-5-5` called with `claude -p`; at most 3 attempts per policy (a draft and 2 revisions); revisions see only failures on 500 development cases drawn with seed 11, never evaluation cases; the evaluation set is every state of the domain; the flow schema (node types: `check_verified`, `branch` on `days`, `flex` or `airline` with a comparison and two targets, `outcome` with `full`, `partial` or `deny`, `escalate`); and what counts as a pass (the flow differs from the policy function on 0 states). Define the three wordings used for the runtime baseline in `wordings.py` (templates that render the same case as a sentence, a short form and a terse form) and commit that file with the protocol.
  Acceptance: `git log --oneline -- data/results/25_workflow_authoring/protocol.md` shows a commit, and `policy_small.md` and `wordings.py` exist.
  Files: data/results/25_workflow_authoring/protocol.md, policy_small.md, wordings.py
  Done: commit 25b6adc holds `protocol.md`, `policy_small.md` and `wordings.py` and nothing else; `git log --oneline -- data/results/25_workflow_authoring/protocol.md` shows it. Citations checked and correct: `gate.refund_outcome` is at `gate.py` line 43 and matches `plain` in notebook 07 cell 9; R1 to R5 are `POLICY` in cell 3 (the five names in `policy_small.md` equal the notebook's, checked by script); the domain is 366 x 2 x 2 x 2 = 2,928. Measured with the plan's seeds and written into the protocol: of the 500 development states (seed 11), 242 are unverified and only 1 is a verified state at one of the 16 boundary combinations; of the 500 random runtime cases (seed 23, drawn from the 1,448 verified non-boundary states so the total is exactly 516 cases), 493 are `full`, 6 `partial`, 1 `deny`, so an always-`full` decider scores 493 of 500 there, and the analysis reports that rate beside every accuracy. The tool-disabling flag is `--tools ""` (`claude --help`); the protocol also fixes `--safe-mode`, `--no-session-persistence` and an empty scratch directory, to be confirmed against the log in task 1.3. Wordings tests (19) are in `test_workflow_authoring.py`; two mutations of `wordings.py` each failed a test. Note for task 3.1: the domain of the 49-rule policy (366 days x 6 fares x 4 tiers x 4 channels x 10 regions x 2,001 amounts x 2 flex) is 1,406,142,720 states, so the exact comparison there has to work by partition, not by listing every state, to stay under 30 seconds; the protocol leaves the method to a committed addendum before that call.
- [x] 1.2 Write `flow.py` (a loader, an interpreter that runs a flow on a state and returns an outcome or a node trace, and a validator) and `test_workflow_authoring.py`. The validator checks: every node id referenced exists; every path from the start ends in an `outcome` or `escalate`; there is no cycle; every one of the 2,928 states reaches a terminal node; no state with `verified` false reaches an `outcome` node. Tests cover each failure with a small hand-made flow, a correct hand-written flow that matches the policy function on all 2,928 states (written by you to prove the validator and interpreter work, never shown to the authoring model and not the artifact under test), and a one-line mutation of it (change one threshold) that the exhaustive comparison catches. The tests must not import torch or call a model.
  Acceptance: `.venv/bin/python -m pytest -q test_workflow_authoring.py` passes in under 10 seconds.
  Files: data/results/25_workflow_authoring/flow.py, test_workflow_authoring.py
  Done: `flow.py` holds `DOMAIN` (2,928 `State(days, flex, airline, verified)` tuples in the protocol order), `reference(state)` (`gate.refund_outcome`, or `escalate` when unverified), `loads_flow`/`load_flow`, `run(flow, state)` returning `Run(outcome, trace)`, `validate(flow)` returning a report dict (`ok`, `errors`, `warnings`, `states_reaching_terminal`, `unverified_reaching_outcome`), `compare(flow, states, limit=10)` and `mutate_threshold(flow, node_id, delta)`. The plan cites no `file:line` in this task; the protocol's `gate.py` line 43 for `refund_outcome` was re-checked and is correct. `.venv/bin/python -m pytest -q test_workflow_authoring.py` gives 105 passed in 0.56 s (86 new), the full suite gives 888 passed in 36 s, and `grep -c "import torch" test_workflow_authoring.py` prints 0 (a subprocess test loads `flow.py` with torch made unimportable). The hand-written flow (`HAND_FLOW` in the test file) agrees with the policy function on 0 of 2,928 states; changing its 14 to 13 gives 1 disagreement (days 13, standard fare, customer cancelled: `partial` expected, `full` got); a flow that skips `check_verified` leaks 1,464 unverified states (366 x 2 x 2). Nine one-line mutations of `flow.py` (no cycle check, leak not counted, `>=` as `>`, bool as a whole number, dangling reference not reported, `escalate` allowed as an outcome value, reference ignoring `verified`, `then`/`else` swapped, domain order swapped) each failed a test. Pinned by test: the domain order reproduces the protocol's seed-11 numbers (242 unverified of 500, 1 verified boundary state). For task 1.3: the development set is `random.Random(11).sample(flow.DOMAIN, 500)`, and `compare(flow, dev)` gives the failing cases in order. For task 1.4: the mutation check is `flow.mutate_threshold(frozen, node_id, delta)` on a days branch, tried per days branch until `compare` counts more than 0. Design notes: unreachable nodes are a warning, not an error; the state check runs only when the structural checks pass; `compare` counts a flow that cannot run on a state as a disagreement there (got `None`, with the error). `flow.py` fixes the schema for the 5-rule policy only; task 3.1 needs an addendum for the 49-rule fields.
- [ ] 1.3 Write `author.py`, which calls `claude -p --model claude-sonnet-5-5 --output-format json` with the policy prose and the schema (one call, tools disabled), parses the flow JSON from the reply, runs the validator, then compares with the policy function on the 500 development cases, and on any failure builds a revision prompt that lists up to 10 failing development cases (inputs and the policy's outcome) and calls again, up to 3 attempts. It appends every prompt, raw reply, usage and model id from the JSON output to `author_log.jsonl`, counts calls, and refuses beyond 8 in total. Run it for the small policy, then commit `flow_final.json`, `author_log.jsonl` and `author.py` with explicit paths. The frozen flow may not change after this commit.
  Acceptance: `flow_final.json` is committed after the protocol commit; `author_log.jsonl` names the model id returned by the tool; the number of calls is at most 3; `git log --oneline -- data/results/25_workflow_authoring/flow_final.json` shows one commit.
  Files: data/results/25_workflow_authoring/author.py, flow_final.json, author_log.jsonl
- [ ] 1.4 Write `evaluate_flow.py` and run it once on the frozen flow: the interpreter on all 2,928 states against the policy function (count of disagreements, the first 10 listed with the trace), the validator findings, the 16 boundary combinations (days 1, 2, 13 and 14 crossed with flexible and airline-cancelled) reported separately, and a mutation check (apply the one-line mutation from the tests to a copy of the frozen flow and report that the exhaustive comparison counts more than 0 disagreements). Write `flow_results.json`.
  Acceptance: `flow_results.json` exists with `states: 2928`, an integer `disagreements`, and `mutation_disagreements` greater than 0.
  Files: data/results/25_workflow_authoring/evaluate_flow.py, data/results/25_workflow_authoring/flow_results.json

### Acceptance Criteria
**Happy Path** — Given the policy prose and the schema, When the authoring model replies with a flow, Then the validator accepts it or the revision loop shows it the failing cases.
**Edge Cases** — A reply with extra text around the JSON is parsed; a reply with no JSON counts as a failed attempt and a revision.
**Error States** — If the `claude` command is missing or returns a non-zero exit code, `author.py` stops with the exit code and writes nothing to `flow_final.json`.
**Non-Functional** — The call counter never exceeds 8, and `.venv/bin/python -m pytest -q` passes.

## Phase 2: Runtime baseline
Serves: benefit 2
- [ ] 2.1 Write `runtime_baseline.py` for the small policy: the local model `Qwen/Qwen3-1.7B` from the Hugging Face cache, loaded offline as `05_langgraph_cascade.ipynb` loads it (about line 775 of the notebook source), `enable_thinking=False`, greedy decoding, `max_new_tokens=8`. Each prompt holds `policy_small.md` and one case rendered in one of the three wordings, and asks for one word: `full`, `partial` or `deny`. The cases are the 16 boundary combinations at days 1, 2, 13 and 14 plus 500 random verified states drawn with seed 23 (disjoint from the development seed), each in 3 wordings, 1,548 generations. It appends one JSON line per generation to `runtime_outputs.jsonl` with a flush, prints one line per generation (case id, wording, outcome, seconds, swap used), resumes by skipping completed (case, wording) pairs, and writes `runtime_manifest.json` (model path, versions, settings, swap and load at start). Tests cover the parser (a valid word, a word with punctuation, an invalid reply) and resume, without importing torch.
  Acceptance: `.venv/bin/python -m pytest -q test_workflow_authoring.py` still passes, and `grep -c "import torch" test_workflow_authoring.py` prints 0.
  Files: data/results/25_workflow_authoring/runtime_baseline.py, test_workflow_authoring.py
- [ ] 2.2 Run `runtime_baseline.py --limit 3` (3 cases, 9 generations) in the foreground, write `runtime_probe.json` with seconds per generation and the projected minutes for 1,548, read the 9 outputs, and delete those lines from `runtime_outputs.jsonl`. If the projection is above 240 minutes write `STOP.md` with the number and mark tasks 2.3 and 3.1 `[~]` with the reason instead of running them. Otherwise launch the full run in its own detached session: `screen -dmS wf25 bash -lc 'cd ~/deterministic-ai-workshop && exec .venv/bin/python data/results/25_workflow_authoring/runtime_baseline.py >> data/results/25_workflow_authoring/runtime.log 2>&1'`, wait until `runtime_outputs.jsonl` has 20 lines, read them (not all invalid, seconds within 2x of the probe), and write `LAUNCH.md`. Do not wait for the run to finish in this task.
  Acceptance: `runtime_probe.json` has a numeric projection; `screen -ls` lists `wf25` and `runtime_outputs.jsonl` has at least 20 valid lines, or `STOP.md` exists.
  Files: data/results/25_workflow_authoring/runtime_probe.json, data/results/25_workflow_authoring/LAUNCH.md, data/results/25_workflow_authoring/runtime.log
- [ ] 2.3 When `runtime_outputs.jsonl` has 1,548 lines (the supervisor may relaunch the session; the script resumes), write `analyze.py` and run it. It writes `results.json` with: the runtime model's accuracy against the policy function over the 516 cases and per wording (Wilson 95% intervals; intervals treat cases as independent), accuracy on the 16 boundary combinations; the share of cases for which the three wordings gave three different outcomes and the share for which all three agreed; an exact McNemar test of the runtime model against the frozen flow on the cases where exactly one is right (the flow is right on all of them if `disagreements` is 0, and then the test is trivial: say so); tokens (prompt plus generated) and seconds per 1,000 decisions for the flow interpreter, the runtime model and the authoring calls (authoring cost once, divided by 1,000 and by 1,000,000 decisions as two columns).
  Acceptance: `results.json` exists, `analyze.py` exits non-zero with the count found if `runtime_outputs.jsonl` has fewer than 1,548 lines, and a test in `test_workflow_authoring.py` recomputes five numbers in `results.json` from the raw files.
  Files: data/results/25_workflow_authoring/analyze.py, data/results/25_workflow_authoring/results.json, test_workflow_authoring.py

### Acceptance Criteria
**Happy Path** — Given the cached model, When `--limit 3` runs, Then 9 lines print with an outcome and seconds each.
**Edge Cases** — An interrupted run resumes without duplicating a (case, wording) pair.
**Error States** — If the model cannot be loaded offline, the script exits non-zero naming the cache path.
**Non-Functional** — One flushed line per generation; the projection is written before the full run starts.

## Phase 3: The long policy with one conflict
Serves: benefit 3
- [ ] 3.1 Read cells 10 to 13 of `07_policy_check.ipynb` (the generated policy of 48 rules plus the 49th rule that conflicts at one boundary value, and the first-match priority semantics). Render the 49 rules as prose in `policy_big.md` with a deterministic script (`render_big.py`), stating the priority semantics in one sentence exactly as the notebook defines them, and do not mention the conflict. Run `author.py` for the big policy (the call budget in the protocol still applies; if the semantics cannot be stated unambiguously in prose, write `NOTE.md` saying why and mark this task `[~]` with the reason). Compare the frozen big flow with the notebook's outcome function on every state of its domain, report the number of disagreements and which outcome the flow gives at the conflicting boundary, and record whether the authoring model's reply mentions a conflict, overlap or ambiguity (quote the sentence if it does). Write `big_results.json` and commit the frozen big flow before running the comparison.
  Acceptance: `big_results.json` has an integer `disagreements`, `boundary_outcome`, and `reply_mentions_conflict` as true or false with the quoted sentence or null; `flow_big_final.json` is committed before `big_results.json`.
  Files: data/results/25_workflow_authoring/render_big.py, policy_big.md, flow_big_final.json, big_results.json

### Acceptance Criteria
**Happy Path** — Given the rendered policy, When the authoring model replies, Then the flow is frozen and compared on every state.
**Edge Cases** — If the flow fails the validator after 3 attempts, record the failure and the last validator message in `big_results.json` instead of retrying.
**Error States** — If the call budget is exhausted, the script stops and records the count.
**Non-Functional** — The comparison runs in under 30 seconds.

## Phase 4: Record
Serves: benefits 1, 2, 3
- [ ] 4.1 Write `data/results/RESULTS_workflow_authoring.md` and `data/results/25_workflow_authoring/README.md`: what was run, the settings, one table per phase with numbers copied from the results files, what each result shows and does not show (one policy for the small flow, five rules where a plain function is cheaper than any flow, one authoring model, one run, a 1.7-billion-parameter runtime baseline that is not the strongest possible, wordings written by us, no check that the policy prose matches the business's intent), the commit hashes, and the authoring model id exactly as the tool returned it. State plainly that the runtime baseline is the book's small-model tier, not an LLM-tier model. Spot-check five numbers against the JSON files by grep and say so.
  Acceptance: five numbers in the summary appear verbatim in `results.json`, `flow_results.json` or `big_results.json`; the summary names the model id from `author_log.jsonl`.
  Files: data/results/RESULTS_workflow_authoring.md, data/results/25_workflow_authoring/README.md

### Acceptance Criteria
**Happy Path** — A reader of the summary alone can state the three results and their limits.
**Edge Cases** — A task marked `[~]` is reported with its reason, not omitted.
**Error States** — Not applicable (a document).
**Non-Functional** — `.venv/bin/python -m pytest -q` passes on the final tree.

## Open decisions
- Whether to add a strong runtime baseline (a named API model applying the policy per case). It buys the comparison the vendors' claim is about, an LLM at runtime, and costs an API budget and the `anthropic` package, neither of which this repo has. Not done: no budget is set, and nothing in the repo calls an API.
- Whether to repeat the authoring with a second author model. It buys a measure of how much the result depends on who wrote the flow and costs up to 8 more calls.

## How this reaches users
The book's cascades chapter 1.7, the proposal's "LLM as author, not runtime" principle and the appendix slide on authoring cite it; the author's session updates those after the run. In this repo the entry points are `data/results/RESULTS_workflow_authoring.md` and `data/results/25_workflow_authoring/README.md`.

## Sequencing — what can ship independently
- Phase 1 ships independently (code, tests, a frozen flow and its exhaustive check).
- Phase 2 waits for phase 1 only for the shared files; its long run ships with its analysis.
- Phase 3 ships independently after phase 1.
- Phase 4 waits for phases 1 to 3.
