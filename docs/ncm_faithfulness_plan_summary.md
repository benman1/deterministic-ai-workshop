# Execution summary: ncm_faithfulness_plan

Date: 2026-11-11. Plan: `docs/ncm_faithfulness_plan.md`. Execution stopped because the plan is complete: all 14 tasks are `[x]`, none is `[ ]` or `[~]`.

## What was implemented

| Task | What | Commits |
|---|---|---|
| 1.1 | `~/ncm-study/` (outside every repo): venv, NCM clone at `c70274273f`, XSum checkpoint and data, seven-line CPU patch | `7f6dc10` notes, `21a5b18` plan |
| 1.2 | `ncm_generate.py`, `test_ncm_generate.py`, first 20 NCM summaries with the article text each model read | `0c17765`, `ff5953b`, `d5a7bd0`, `10541e2` notes, `acd0768` plan |
| 1.3 | Timing review: median 27.10 s per summary, 300 documents project to 135.5 min, so N = 100 | `cb0ca0c` notes, `58dbdcc` plan |
| 2.1 | Scorer chosen: MiniCheck-RoBERTa-Large (355,361,794 parameters, MIT) | `fa74827` notes, `7d739f9` plan |
| 2.2 | `score_faithfulness.py` and tests; all 777 validation and 558 test AggreFact-XSum rows scored; threshold 0.07 from validation only | `1766bfe`, `8dfd5f8`, `93f8bb8`, `3b20594`, `66c798e`, `2a101eb`, `47f803d`, `27e8145`, `5c40196` (article-id bootstrap fix), `0092db4`, `9767d78`, `6815353`, `6c1b730`, `6673ae4` notes, `b8ec5ae` plan |
| 2.3 | `decide` and `decide --check`; decision USABLE | `231fca8`, `baa89d8`, `3a39ae6` notes, `31be4e5` plan |
| 3.1 | `qwen_generate.py` and tests; Qwen3-0.6B and Qwen3-1.7B on documents 0 to 19; `require_usable_scorer` precondition | `e6ec60d`, `5ca6411`, `a881e76`, `6c13318`, `00eb3a5`, `7a5b014` notes, `49fa46b` plan |
| 3.2 | `reference_control.py` and tests; human reference summaries as a control | `1c4227a`, `38534b3`, `fb43437`, `7d99937` notes, `5fa4cdf` plan |
| 3.3 | All four systems extended to documents 0 to 99; NCM 20-document repeat identical | `d6a8046`, `280a56b`, `bbcea7d`, `f6fa3fd` notes, `edf6c35` plan |
| 4.1 | `score_summaries.py`, `scores.jsonl` (400 rows), `scores.meta.json` | `3674bec`, `db54d29`, `203d27e`, `af804fe`, `5bcae63` notes, `740a1da` plan |
| 4.2 | `ncm_faithfulness_summary.py` and tests; generated table and paired tests in the results file | `2f300c1`, `318072f`, `62f140e`, `7c35a22`, `a6cabb0` notes, `e945f69` plan |
| 4.3 | `ncm_faithfulness_examples.py`, tests, the AI reading of documents 0 to 19, examples section | `92ceaaa`, `8f97608`, `7e9a4ea`, `0c8e171`, `569f5d1` notes, `9ae50f8` plan |
| 4.4 | Decision section, `test_ncm_faithfulness_decision.py`, outline edit | `160b8a0`, `6fd412f`, `6143abe` notes, `a4465e7` plan |
| 4.5 | Reproducibility record, claim-evidence map, `test_ncm_faithfulness_reproducibility.py`, one word removed from the outline | `6d651c9`, `8d9d67c`, `56c602b` notes, `28a6c19` plan |

Result, as `data/results/RESULTS_ncm_faithfulness.md` records it (100 XSum test documents, 0 to 99, same article text for every system):

| System | Unsupported at 0.07 | Wilson 95% | ROUGE-L |
|---|---|---|---|
| NCM | 76 of 100 | 66.8 to 83.3 | 27.3 |
| Qwen3-0.6B | 11 of 100 | 6.3 to 18.6 | 16.2 |
| Qwen3-1.7B | 11 of 100 | 6.3 to 18.6 | 17.6 |
| Reference (control) | 55 of 100 | 45.2 to 64.4 | not applicable |

- NCM's share is higher, not lower. Holm-corrected exact McNemar p is 2.44e-16 (against 0.6B) and 1.64e-17 (against 1.7B), +65.0 points against each. By the pre-registered rules H1 and H2 are not supported and H3 (ROUGE-L) is supported.
- The scorer is usable: test balanced accuracy 0.7043, 95% interval 0.6678 to 0.7401, n = 558.
- The gap is probably overstated. On the first 20 documents one AI reader puts the NCM-minus-Qwen gap at 40 and 45 points against the scorer's 75 and 70. The results file states this limit beside the decision, together with the reference control, the 512-token reading window (39 of 100 articles are longer) and the mix of model size and training.
- The outline (`DETAILED-OUTLINE.md` heading 4.3) now quotes the result and its limits. The `BOOK-PROPOSAL-Packt.md` sentence is unchanged, because nothing measured contradicts it.

## What was deferred

- **300 documents.** The plan's step 300 was not run. Task 1.3 projected 135.5 minutes for NCM alone against a 120-minute limit, so N = 100 as pre-registered.
- **ELF-B XSum checkpoint** as a second non-autoregressive comparator. It is the plan's open decision and is Ben's to take. Nothing was run.
- **Notebook 26.** The plan's "How this reaches users" says a notebook is built from these numbers after the script has run. It is not a numbered task, so it was not started.
- **Human check of the reading.** The 80 labels on documents 0 to 19 come from one AI reader (Claude Sonnet 5.5), one pass, no second reader and no interval. The results file says so in the first line of the examples section.
- **Three of 17 wall-clock rows** in the reproducibility record are not checked against a file: the reference run on documents 0 to 19, the results-table script, and the AI reader. The first NCM 20-document run has no stage file (model time only).
- **Book proposal.** `BOOK-PROPOSAL-Packt.md` was left alone on purpose (see above).

## Issues encountered

- **Machine load.** Generation ran 2 to 2.4 times over the estimates because other jobs held the CPU. The outputs matched on repeat and nothing in the code needed a fix. Seconds per summary are load, not model speed (the same NCM text took 27.10 s and 64.45 s median in two runs).
- **Test split scored in pieces.** The Mac was suspended and the harness killed three runs in task 2.2. The last 426 rows ran in one 31.8-minute run.
- **Bootstrap grouping bug (2.2).** Articles were identified by a hash of their text (483 groups) and split four ids that carry two near-identical texts. It now uses the AggreFact `id` (479 groups), with a test that failed on the old code.
- **`wilson_interval(0, n)` returned 1.4e-17** instead of 0 (4.2). Fixed, with a test.
- **Outline sentence E still said "good generation" (4.5).** Task 4.4 had removed those words from the key sentence because 76 of 100 NCM summaries are flagged. A test written first failed, and one word was deleted.
- **Weak checkers, tightened.** Deliberate breaks of the 4.3 checker (2 of 31 survived), the 4.4 checker (0 of 10) and the 4.5 checker (2 of 15) each produced a new test for the survivors.
- **The outline is not under git.** `DETAILED-OUTLINE.md` lives in `/Users/ben/Dropbox/projects/deterministic_ai`. The before copies for its two edits are `/tmp/DETAILED-OUTLINE.before.md` and `/tmp/DETAILED-OUTLINE.before45.md`, which are not durable. The reproducibility tests read the live outline, so they fail if it is edited without the map following.
- **Commit order in the closing commits.** `6d651c9` (results file) names `test_ncm_faithfulness_reproducibility.py`, which `8d9d67c` adds two commits later. A checkout of `6d651c9` alone has the file without its test.
- **`scores.meta.json`** records `edf6c35f80 (script modified since)` for `score_summaries.py`, because the run came before the commit. The results file records `3674bec380`, the commit that adds the script.
- **`docs/ncm_chain.err`** is modified in the working tree again after the last commit (`de8b9d5`). It is the wiggum chain's own log, written by the run, and is not committed here.

## Verification (run on 2026-11-11, swap 65% of 3 GB, load average 8)

| Check | Result |
|---|---|
| `python -m pytest -q` (whole suite) | 736 passed in 46.06 s |
| `ruff check` on the 16 NCM scripts and test files | All checks passed |
| `score_faithfulness.py decide --check` | exit 0, prints `Decision 2.3: USABLE. Test balanced accuracy 0.7043 ...` |
| `score_summaries.py --check` | exit 0, 400 (system, document) pairs, 4 systems, 100 documents |
| `reference_control.py --check` | exit 0, same indices in all four files, documents 0 to 99 |
| `ncm_faithfulness_summary.py --check` | exit 0, the generated block (64 lines) matches a fresh recomputation |
| `ncm_faithfulness_examples.py --check` | exit 0, the examples section (180 lines) matches a fresh recomputation |

The `--check` commands ran under `~/ncm-study/.venv/bin/python`. The pytest and ruff run used the workshop `python`. The hand-written decision, reproducibility record and claim-evidence map have no generator. `test_ncm_faithfulness_decision.py` and `test_ncm_faithfulness_reproducibility.py` tie them to the tables, the outline, the clone, the venv, `sysctl`, the Hub metadata and git, and both passed in the 736.

## Issue ledger

The repo keeps none, so no entry was closed or created.

- No `ISSUES.md`, `TODO.md`, `ROADMAP.md`, `CHANGELOG`, `docs/issues*` or `*_issue.md` is tracked.
- `README.md` does not mention this work.
- `gh issue list --state all` on `benman1/deterministic-ai-workshop` returns no issues.
- The only status record is the plan's own `[x]` marks and Done notes, plus `docs/ncm_faithfulness_notes.md`, which is the working record. All 14 plan tasks are marked done there.
- There is no remote issue to close and no task stays open. The one open item is a decision, not a task: whether to add the ELF-B comparator.

## Why execution stopped

Complete. Every task in `docs/ncm_faithfulness_plan.md` is `[x]`, the whole suite passes, and all five `--check` commands exit 0 against the committed files.
