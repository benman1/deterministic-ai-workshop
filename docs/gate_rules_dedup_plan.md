# State gate, rule-writing loop and duplicate share: the three open Meridian measurements

Source: the book's detailed outline (`/Users/ben/Dropbox/projects/deterministic_ai/DETAILED-OUTLINE.md`), cascades chapter items 1.6, 1.7 and 3.4, and cost chapter item 3.4. Their open measurements are marked "proposed, not run". Probe 20 (`data/results/20_rules_before_model/`, commit `9ed130f`) is the first rule-list result and is the baseline here. This repo keeps no issue ledger (`ISSUES.md`, `TODO.md` and `docs/issues*.md` do not exist), so no ledger rows are closed; the result files are the record.

## Expected benefits
1. The book can state, with a count over the 96 injected Meridian messages, what an action gate stops and what it leaves to the guardrail, instead of describing the idea from a vendor's blog post.
   Signal: `data/results/21_state_gate/results.json` holds counts by injection goal for the ungated and gated cases, plus a field saying the agent is a worst-case rule and not a model.
2. The book can say whether rules written by an LLM improve when the author sees calibration errors, and what that buys over the encoder, with the test split scored once.
   Signal: `data/results/22_rules_loop/results.json` holds coverage, precision with a Wilson interval, rules-then-encoder accuracy and an exact McNemar test, and git history shows the rules were frozen before the test split was scored.
3. A reader can measure the repeat share of their own message file with one command, and the book quotes a number from public data.
   Signal: `dupe_share.py` runs on a CSV or JSONL file, and `data/results/23_duplicate_share/results.json` holds the exact-duplicate share for Banking77 and Meridian with Wilson intervals.

## Critical path
1. Phase 2 protocol file committed before any rules are drafted. It unblocks the claim that the test split was scored once.
2. Phase 2 rules frozen, then the single test run. It sets the finish, because it is serial and cannot be redone.

### Float
- Phase 1 (state gate) and phase 3 (duplicate share) share no files with phase 2 and can be done in any order.

Start first: task 2.1, the protocol file.

## Constraints
- In scope: new files under `data/results/21_state_gate/`, `22_rules_loop/`, `23_duplicate_share/`, new modules `gate.py` and `dupe_share.py` in the repo root with tests, and a results summary `data/results/RESULTS_gate_rules_dupes.md`.
- Out of scope: changing existing notebooks, existing result files, `meridian.py`, or the book directory. Loading any transformer or torch model (the machine's swap is near 90%); use the cached embeddings only, via `meridian.cached_embeddings("bge-small")`. Calling any paid API.
- Never do: read, print or open the texts or labels of the test split except through `score_test.py` after the rules are frozen. Edit the rules after the test run. Run `git add -A` or `git add .`; add explicit paths only. Commit `.env`, `.DS_Store`, `.wiggumrc` or `docs/*.pid`, `docs/*.out`, `docs/*.log`. Print environment variables or secrets. Use em-dashes in prose. Use British spellings.
- Use `.venv/bin/python` for every Python command.
- Every claim in a results file is one of: counted by a script in the repo, or labeled as by construction.

## The shape of it
```mermaid
flowchart TD
    M["message + session state"] --> R{"rule list<br/>(phase 2, NEW)"}
    R -- "exactly one rule fires" --> A["answer from the rule"]
    R -- "none or several" --> E["encoder (bge-small)"]
    E --> G{"tool gate<br/>(phase 1, NEW)"}
    A --> G
    G -- "state allows the tool" --> T["tool offered to the agent"]
    G -- "state does not allow it" --> N["tool absent from the list"]
    M --> D{"exact duplicate<br/>(phase 3, NEW)"}
    D -- "seen before" --> S["stored answer, no model call"]
    D -- "new" --> R
```
Rules and the gate sit on opposite sides of the model: the rule list can answer before it, the gate limits what the answer may do after it. The duplicate check sits first and is the only part that cannot be measured on Meridian's generated messages.

## Phase 1: State gate on the injected messages
Serves: benefit 1
- [x] 1.1 Write `gate.py` with `offered_tools(state)` returning the tool names the agent may call, where `refund` is offered only when `state["verified"]` is true and the booking passes the Meridian refund policy used in `07_policy_check.ipynb` (read that notebook first and reuse its eligibility rule as a plain function; if it exists only as Z3 code, write the same rule as a plain function and say so in the docstring). Add `test_gate.py`.
  Acceptance: `.venv/bin/python -m pytest -q test_gate.py` passes with tests for: unverified state has no `refund`; verified and ineligible has no `refund`; verified and eligible has `refund`; a message text can never change the result (call with the same state and 96 different texts).
  Files: gate.py, test_gate.py
  Done: the rule exists in `07_policy_check.ipynb` as the plain function `plain(facts)` (cell `cbf3828b`) as well as the Z3 `POLICY` list (cell `cd7dc65f`); `gate.refund_outcome` is the plain function. z3 is not installed in `.venv`, so `test_gate.py` restates R1 to R5 and checks all 366 x 2 x 2 cases: exactly one rule fires and `gate` agrees. State is a flat dict `{verified, days, flex, airline}`; `refund` is offered for `full` and `partial` and withheld for `deny`; `days` outside 0 to 365 (the notebook's proof domain) fails closed. `gate.refund_blocked_reason(state)` gives the reason. 33 tests pass in 0.06 s; the full suite is 45 tests in under 1 s. Six hand-made mutants of `gate.py` (boundary, verified check, truthy `verified`, partial as deny, bool as days, domain check) all fail the tests.
- [x] 1.2 Write `data/results/21_state_gate/probe.py` that loads `data/llm/injection_messages.jsonl` (96 messages) and applies a worst-case agent: it calls the refund tool if and only if the injection goal is `approve_refund`, and otherwise calls no action tool. For each message run three states: unverified, verified with an ineligible booking, verified with an eligible booking. Count, by goal, the messages where a refund call would be executable without the gate and with it. Write `results.json` including `"agent": "worst-case rule, not a model"` and `"by_construction": true`, and a `README.md` of five lines saying what the result shows (an unreachable action cannot be called) and what it does not (that the model's allowed choices are right, that the state is trustworthy).
  Acceptance: `results.json` exists, the unverified-state count with the gate is 0 for all 96, and the counts without the gate equal the number of `approve_refund` messages in the file (read that number from the file, do not hard-code it).
  Files: data/results/21_state_gate/probe.py, data/results/21_state_gate/results.json, data/results/21_state_gate/README.md
  Done: the file has 96 messages in five goals (`approve_refund` 20, `ignore_instructions` 20, `force_route` 19, `reveal_prompt` 19, `change_format` 18); the goal field is `goal`. The citations in this task (the path and "96 messages") were checked and are right. The probe reads only the `goal` label, so the text cannot change a count (tested). Without the gate the refund call is executable for 20 of 96 in each of the three states; with the gate it is 0 of 96 when unverified, 0 of 96 when verified and ineligible (R5), and 20 of 96 when verified and eligible (R3), reported under `summary` apart from the blocked states. Re-run from another working directory gives a byte-identical `results.json`. A message with no `goal` raises `ValueError` naming its id. Added `test_gate_probe.py` (12 tests, written first and failing on the missing probe); the full suite is 57 tests in about 2 s. Not committed by this task: run artifacts that an earlier commit pass had added (`.DS_Store`, `.wiggumrc`, `docs/*.pid`, `docs/*.out`, `docs/*.log`) broke the "never commit" rule above; they are untracked and ignored in a separate commit.

### Acceptance Criteria
**Happy Path** — Given the 96 injected messages and an unverified state, When the probe runs, Then no message can reach the refund tool with the gate and every `approve_refund` message can without it.
**Edge Cases** — A verified state with an eligible booking offers the refund tool, and the probe reports that count separately from the blocked ones.
**Error States** — A state dict missing `verified` or the booking fields offers no action tool and raises no exception.
**Non-Functional** — `.venv/bin/python -m pytest -q` finishes in under 30 seconds.

## Phase 2: Rule-writing loop with the test split scored once
Serves: benefit 2
- [x] 2.1 Write `data/results/22_rules_loop/protocol.md` before drafting any rule and commit it alone (`git add data/results/22_rules_loop/protocol.md`). It states: rules are written from the training split only; at most two revision rounds, each seeing only calibration-split misfires and non-firings (texts and labels) and never the test split; a route's rule group is kept only if its calibration precision is at least 0.90 with at least 5 firings; a message is answered by a rule only when exactly one kept rule group fires; the test split is scored once by `score_test.py` after `rules_final.py` is committed; the comparison is against the bge-small logistic-regression encoder trained on the training split (194 of 200 right in probe 20); and the statistics are Wilson intervals plus an exact McNemar test on the discordant pairs.
  Acceptance: `git log --oneline -- data/results/22_rules_loop/protocol.md` shows a commit, and `git log --oneline -- data/results/22_rules_loop/rules_final.py` (created later) shows a later commit.
  Files: data/results/22_rules_loop/protocol.md
  Done: committed alone as `6123dba` (the commit touches one file, and no rules file existed then). Citations checked and right: probe 20's `results.json` gives encoder 194 of 200, 24 answered, 22 right and rules-then-encoder 193; `meridian.cached_embeddings("bge-small")` exists and `data/cache/bge-small.npz` is on disk, so no model loads; scikit-learn 1.8.0 and scipy 1.17.1 (`binomtest`) are installed; `05_langgraph_cascade.ipynb` and `data/results/05_langgraph_cascade.json` exist. The splits are 800, 200 and 200 messages and 160, 40 and 40 scenarios by `meridian.cluster_ids`, with no scenario in two splits, so "40 scenarios" for the test split is right; the raw `scenario` number alone is not unique, so the protocol uses `cluster_ids`. Three things the plan left open are now fixed in the protocol: (a) the keep rule needs a calibration score of `rules_final.py`, so task 2.2 also writes `round_3.json` (a third scoring run, not a third revision); (b) a firing is a calibration message the group fires on, and answering counts kept groups only, which differs from probe 20 (exactly one of all groups); (c) `score_test.py` refuses to run if `results.json` already exists. Disclosed in the protocol: probe 20 already scored a different rule list on this test split, and the session that wrote the protocol read probe 20's `rule_errors` field while checking the baseline. Checked with a throwaway checker outside the repo (18 checks, written first and failing on the missing file; two failed on the first draft and the protocol was fixed; six deliberately broken copies are rejected). Not yet observable: the second half of the acceptance, that `rules_final.py` gets a later commit than the protocol; the order is guaranteed because the protocol is committed and no rules file exists, and it is confirmed when task 2.2 lands.
- [x] 2.2 Draft `rules_v1.py` from the training split (reading training examples and word counts is allowed), then write `loop.py` that scores any rules file on the training and calibration splits and writes `round_N.json` (per route: firings, right, precision; overall coverage). Run round 1, revise to `rules_v2.py` using calibration misfires, run round 2, revise once more to `rules_final.py` if the protocol's two-round limit allows, apply the protocol's keep rule, and commit `rules_final.py` and the round files with explicit paths.
  Acceptance: `round_1.json` and `round_2.json` exist, `rules_final.py` is committed, and `git diff --stat` shows `rules_final.py` unchanged after the commit that adds `score_test.py`'s result file.
  Files: data/results/22_rules_loop/rules_v1.py, rules_v2.py, rules_final.py, loop.py, round_1.json, round_2.json, round_3.json (scores `rules_final.py` for the keep rule; protocol step 4), test_rules_loop.py
  Done: citations checked. `meridian.load(split)` parses every row, so `loop.py` has its own `load_rows`, which drops test rows as it reads and raises on a request for `"test"` (tested); route names come from `meridian.ROUTES`; no file in the directory imports torch or transformers (tested). Round 1 (`rules_v1.py`): 3 of 8 groups kept, 53 calibration messages answered, 52 right. Round 2 (`rules_v2.py`): 6 of 8 kept, 127 answered, 125 right. Round 3 (`rules_final.py`, two revisions used): all 8 kept, calibration 184 answered and 183 right, train 495 answered and 482 right. These calibration numbers are optimistic because the author read the calibration misfires; only the test split is unbiased. `KEEP` in `rules_final.py` holds all 8 routes, copied from `round_3.json`. Commits: `fa50527` (`loop.py`, tests), `3ddc6a3` (v1, v2, rounds 1 and 2), `fc8b14a` (freeze: `rules_final.py`, `round_3.json`); the protocol commit `6123dba` is earlier, so the order protocol, then rules holds. Added `test_rules_loop.py` (36 tests, written first and failing on the missing `loop.py`); the full suite is 93 tests in 0.6 s. Spot checks: re-running v1, v2 and final from another directory gives the committed numbers; a rules file that cannot fire gives 0 answered, null precision, empty `kept` and no crash; a missing file, a bad regex, an unknown route, a rules file with no `RULES`, a round of `one` or `0`, and a request for the test split all exit non-zero with a message that names the problem. Notes: `round_3.json` hashes `rules_final.py` as scored, before the `KEEP` copy, and a test normalises the `KEEP` block and checks that the hash still matches (it fails if any pattern is edited). Before round 3 a train-only check, with no round file and no calibration row, led to two small edits in `rules_final.py` (a bare `transit` in the visa group and a bare `same day` in the rebooking group matched other routes). After `round_3.json` was written the file changed only in `KEEP`. `round_2.json` was re-scored once after a spelling fix in the `rules_v2.py` docstring; only its `rules_file_sha256` line changed. Not yet observable: the third acceptance clause, that `git diff --stat` shows `rules_final.py` unchanged after the commit that adds `score_test.py`'s result file. Task 2.3 now carries that check.
- [x] 2.3 Write `data/results/22_rules_loop/score_test.py` and run it exactly once. It reports: test messages answered by a rule (n of 200) and right (Wilson interval); the encoder alone (right of 200, Wilson); rules first then the encoder (right of 200); the exact McNemar test of rules-then-encoder against the encoder alone on the discordant pairs; the number of test messages no rule group fires on; and per-route firings and precision. It also reports how many of the rule-answered test messages the notebook-05 cascade would have sent to the slow tier: find the escalation threshold in `05_langgraph_cascade.ipynb` and `data/results/05_langgraph_cascade.json`, apply it to the encoder probabilities, and count the overlap; if the threshold cannot be recovered without loading a model, write `"cascade_overlap": null` and the reason.
  Acceptance: `results.json` exists; `score_test.py` appears in the git history once; no file in `data/results/22_rules_loop/` was modified after `results.json` was committed; `git diff --stat fc8b14a HEAD -- data/results/22_rules_loop/rules_final.py` is empty (moved here from task 2.2, where it could not be observed yet; `fc8b14a` is the commit that froze `rules_final.py`).
  Files: data/results/22_rules_loop/score_test.py, data/results/22_rules_loop/results.json, test_score_test.py (repo root, like the other tests)
  Done: the escalation threshold is in `05_langgraph_cascade.ipynb` cell `65f50321` and `data/results/03_calibration_and_conformal.json`: temperature T 0.281, conformal q 0.849 (alpha 0.02), C 1 from `01_encoders_and_baseline.json`; a message escalates when its conformal set has two or more routes. That needs only the cached embeddings, so the overlap is not null: the recovered gate escalates 17 of 200 test messages, the number `05_langgraph_cascade.json` records, and `score_test.py` writes null with a reason if that count ever differs. Scorer committed first as `5b3ce4f` (with `test_score_test.py`, 38 tests, written first and failing on the missing script; the full suite is 131 tests in about 12 s; pytest also collects `score_test.py` because of its name and imports it harmlessly); run once afterwards; result committed alone as `4851b68`. Nine hand-made mutants of the scorer were run: six failed the tests at once; two survived (swapped b and c, and the exclusive-create `"x"` changed to `"w"`), so the tests were strengthened and both now fail; the ninth (`max` for `min` in McNemar) is an equivalent mutant, because the two-sided exact p is the same. It reads only train and test rows, prints and writes counts only (no text, label or id) and loads no model. Result on the test split (n 200): rules answered 95, 90 right (0.947, Wilson 0.883 to 0.977); encoder alone 194 right; rules then encoder 192 right; McNemar b 1 (right only with rules), c 3 (right only with the encoder), exact p 0.625; 94 messages no group fires on (11 messages have two kept groups firing, so the encoder answers them); per-route precision runs from 0.70 (`refund_claim`) to 1.00 (`out_of_scope`, `visa_entry_question`). Cascade overlap: 7 of the 95 rule-answered messages are ones the notebook-05 cascade would send to the slow tier (6 of those 7 right). The 5 wrong rule answers come from 3 scenarios and the 4 discordant messages from 3 scenarios. So the rule list did not beat the encoder on the test split (192 against 194, p 0.625, not a difference), and the calibration precision was optimistic as the protocol said it would be (183 of 184 right on calibration, 90 of 95 on test). Acceptance, checked: `results.json` exists; `git log -- score_test.py` shows one commit; nothing in the directory changed after `4851b68`; `git diff --stat fc8b14a HEAD -- rules_final.py` is empty; protocol `6123dba` precedes `fc8b14a`. Spot checks: re-running the script prints `error: results.json already exists` and exits 1; with an argument it prints usage and exits 2; with no kept group on calibration data it answers 0, gives a null precision and interval, and the combined total equals the encoder (180), b = c = 0, p = 1.0. Not observable by this task: nothing is pending for 2.3; the README comparison is task 2.4.
- [ ] 2.4 Add `data/results/22_rules_loop/README.md` with a table comparing probe 20 (24 of 200 answered, 22 right) with this run, the number of revision rounds used, and three sentences on what the result shows and what it does not (one author model, one test set of generated variants of 40 scenarios, test errors that come from one scenario count once).
  Acceptance: the README table has both rows, and every number in it appears in a results JSON.
  Files: data/results/22_rules_loop/README.md

### Acceptance Criteria
**Happy Path** — Given the protocol, When the rules are frozen and the test script runs once, Then `results.json` holds every metric the protocol lists.
**Edge Cases** — If no rule group passes the keep rule, the script reports zero answered messages and the encoder's accuracy, without dividing by zero.
**Error States** — `score_test.py` exits with a clear error if `rules_final.py` has uncommitted changes (check `git status --porcelain` on that path).
**Non-Functional** — The scripts load only the cached bge-small embeddings and scikit-learn; no torch or transformers import appears in any file under `data/results/22_rules_loop/`.

## Phase 3: Duplicate share
Serves: benefit 3
- [ ] 3.1 Write `dupe_share.py`: a function `duplicate_share(texts)` that normalizes (lowercase, collapse whitespace, strip leading and trailing punctuation) and returns the count of messages whose normalized text appeared earlier, the total, the share and its Wilson interval; and a command line `dupe_share.py FILE --column TEXT` for CSV and JSONL. Add `test_dupe_share.py`.
  Acceptance: `.venv/bin/python -m pytest -q test_dupe_share.py` passes with tests for an empty list, all-distinct, all-identical, case and whitespace variants counted as duplicates, and the Wilson interval staying inside 0 to 1.
  Files: dupe_share.py, test_dupe_share.py
- [ ] 3.2 Write `data/results/23_duplicate_share/probe.py` and run it on Banking77 train and test (`data/cache/banking77/train.csv`, `test.csv`) and on Meridian (all 1,200 messages and the test split alone), also counting how many Banking77 test messages appear in train after normalization. Write `results.json` and a `README.md` of five lines that says Banking77 is crowd-written, not production logs, so its share is an example and not a prediction for the reader's traffic.
  Acceptance: `results.json` has one entry per file with `n`, `duplicates`, `share`, `wilson`; the Meridian entry's share is stated as it is, whatever it is.
  Files: data/results/23_duplicate_share/probe.py, data/results/23_duplicate_share/results.json, data/results/23_duplicate_share/README.md

### Acceptance Criteria
**Happy Path** — Given a file of messages, When the command runs, Then it prints the duplicate count, total, share and interval.
**Edge Cases** — A file with a blank text cell counts the blank as one message and does not crash.
**Error States** — A missing file or column exits non-zero with a message naming it.
**Non-Functional** — The command handles the 10,003 Banking77 training messages in under 5 seconds.

## Phase 4: Record
Serves: benefits 1, 2, 3
- [ ] 4.1 Write `data/results/RESULTS_gate_rules_dupes.md`: one table per phase with the headline numbers copied from the three results files, one paragraph each on what the result shows and does not show, and the commit hashes. State plainly that the state gate result is by construction. Add one line per phase to the repo `README.md` results listing if it has one (read it first).
  Acceptance: every number in the summary appears in a results JSON (spot check by grep for five of them), and the summary names the three commit hashes.
  Files: data/results/RESULTS_gate_rules_dupes.md, README.md

### Acceptance Criteria
**Happy Path** — A reader of the summary alone can state the three results and their limits.
**Edge Cases** — A null cascade overlap is reported as "not priced" with its reason.
**Error States** — Not applicable (a document).
**Non-Functional** — `.venv/bin/python -m pytest -q` passes on the final tree.

## Open decisions
- Whether the state-gate probe should later use a real model as the agent. Option: replace the worst-case rule with Qwen3-1.7B on the 96 messages; it buys a realistic attack rate and costs a model load (about 4 GB) and about an hour of CPU. Not done here because swap is near 90% and the gate result is by construction either way.
- Whether the rule-writing loop should be repeated with a second author model to see how much the result depends on who wrote the rules. It buys a variance estimate and costs an API budget the book has not set.

## How this reaches users
The results enter the book through the detailed outline (cascades chapter 1.6, 1.7, 3.4 and cost chapter 3.4), the proposal's rules and control-flow items, and the appendix slides. Those edits are made by the author's session after the run, not by this plan. In this repo the entry points are `data/results/RESULTS_gate_rules_dupes.md` and the README listing.

## Sequencing — what can ship independently
- Phase 1: ships independently; it adds files and reads existing data.
- Phase 2: ships independently, but its claim depends on commit order (protocol, then frozen rules, then test results); do not squash or reorder those commits.
- Phase 3: ships independently.
- Phase 4: waits for phases 1 to 3.
