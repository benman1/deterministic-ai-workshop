# Execution summary: the mean-pooled head in the Qwen router repo

Plan: `docs/hf_meanpool_plan.md`. Run: `wiggum execute docs/hf_meanpool_plan.md`, 10 December 2026 08:15 to 11:02 UTC (`docs/hf_meanpool_plan.log`, 5 iterations of 13). Execution stopped because: complete. The log ends with `stop: all tasks complete after iteration 5`, and the plan has 5 boxes, 5 `[x]`, 0 `[ ]`, 0 `[~]`.

We wanted a buyer to load `chelseaai/meridian-router-qwen3.5-0.8b` and run both heads, so a visitor can reproduce the 192 of 200 result from the same weights. Ben decided this on 10 December 2026 (`docs/hf_release_plan.md`, "Decisions by Ben"). It is done. The repository holds the last-token head (181 of 200, primary) and the mean-pooled head (192 of 200, post hoc), a three-line example script and a card section, and a round trip from the private repository reproduces both. All three Hub repositories are still **private**. The full record is `docs/hf_release_summary.md`; this file does not repeat it.

## What was implemented

| Task | Result | Commits |
|---|---|---|
| 1.1 Head and loader | `release/hf/qwen/fit_mean_head.py` writes `head_mean_pooled.safetensors` (139,904 bytes, SHA-256 `3c78ea8a3bd6...`) from the stored features with the same C-on-calibration rule. `mean_pooled_example.py` (15 lines) averages the final-norm hidden state over the attention mask. Recomputed from the file and the features alone: 192 of 200, 0 differing from the stored predictions. `results.json` gained a `mean_pooled_head` block with the hash and `post_hoc: true`. 20 tests. | `239b241` to `32c852b` |
| 1.2 Run on the real model | `mean_pooled_check.py` ran the example on Hetzner (fp32, one message at a time) on the Hub copy of model A: 192 of 200 right, 0 differing, 0.646 s per message, peak 2,549 MB. This also shows the packaged backbone gives the base model's mean vectors. 28 tests. | `c80481d` to `1465168`, fix `64d8024`, `f4aa89b` |
| 2.1 Card and bundle | A card section "A second head on mean-pooled features" whose figures all come from `results.json` through placeholders. The bundle builder copies both new files, refuses a head with another hash, and the Hetzner rebuild gives 13 files (3,432,747,748 bytes) with `model.safetensors` unchanged (`268acbe9d89c...`) and two identical builds. Link check exit 0. 22 new card tests, 7 new bundle tests. | `9afe060` to `3525413` |
| 2.2 Upload and round trip | `meanpool_release.py` stages, uploads and records. New head commit `38f452e25cc074425de64ba2dee2eb9fb31ec4ea`; the weights were found on the Hub and not sent again. Downloaded into an empty folder and run on Hetzner: last-token head 181 of 200 and mean-pooled head 192 of 200, 0 of 200 differing for both, largest logit difference 5.53e-06, anonymous requests 401. 63 tests. | `d9fc790` to `5f21f3d` |
| 3.1 Record | Summary, manifest, the "Decisions by Ben" block and a workplan line updated. `release/hf/hub_read.py` (read-only) read the three repositories at 10:39 UTC: all private, 13 of 13, 16 of 16 and 4 of 4 files match by size and hash, six anonymous requests 401. 16 tests for the reader, 16 added to `test_hf_release_summary.py`. | `4dc44e0` to `2024501` |

55 commits from `234ab0e` (the plan) to `2024501`, 51 files, 7,625 insertions and 38 deletions, all under `release/hf`, `docs` and the root `test_hf_*.py`. `git log --oneline 234ab0e^..2024501` lists them.

| Head of model A | Test, right of 200 | Cluster 95% interval | Cross-validation, right of 1,200 | Cluster 95% interval |
|---|---|---|---|---|
| Last token (primary) | 181 (0.905) | 0.860 to 0.945 | 1,080 (0.900) | 0.881 to 0.919 |
| Mean-pooled (post hoc) | 192 (0.960) | 0.930 to 0.985 | 1,125 (0.938) | 0.917 to 0.955 |

The cluster intervals of the two heads overlap on both measures, so the data do not establish a difference between them. The mean-pooled head is ahead in all five folds and by 11 messages on the test split. The card says both of these things and labels the second head post hoc. The Wilson intervals of the cross-validation (0.882 to 0.916 and 0.922 to 0.950) do not overlap; the card gives the cluster reading, as in the rest of the card. The full table with macro precision, recall, F1 and the weakest route is in `docs/hf_release_summary.md`.

## What was deferred

Nothing in the plan was dropped. Four things stay outside it.

- **Go public.** All three repositories stay private until Ben says `go`. Public access was never tested: the claim that a visitor can run both heads rests on a download from the private repository with the org token.
- **Batched inputs on the real model.** The example runs one message at a time. Padded batches were tested only with a stand-in backbone (task 1.1).
- **The Hetzner token-download route.** As in the first release plan, the download ran on this Mac and the files were copied to Hetzner.
- **The Hetzner disk.** Read at 11:10 UTC: 93% used, 2.8 GB free. The plan's 5 GB line for forward passes on Hetzner is crossed, so a further forward pass there waits for space. The model runs of tasks 1.2 and 2.2 happened when 7.3 GB were free. `/root/miniforge3` (3.3 GB, an environment named `ux-research`) and `/root/ux-research` (1.7 GB) are the largest candidates, and a `python` process there was not started by this plan. Nothing was deleted or stopped. Ben decides.

## Issues encountered

- **`safetensors.numpy.save_file` writes the metadata keys in a new random order on every call**, so "run the fit twice, byte-identical" failed. `fit_mean_head.py` writes the standard layout itself with sorted keys. `head.safetensors` has the same property and stays as it is, because its hash is pinned on the Hub.
- **One flaky test.** The wiggum verify step after task 1.2 reported 1 failed and 2,994 passed. The failing test held a per-gap timing bound on a stub that sleeps 50 ms, and a late read breaks that bound on a busy machine. Replaced by a scripted-clock test and lower-bound checks (`64d8024`). A real-clock repeat could not reproduce it; the scripted clock did.
- **Plan citations corrected in place.** `publish.py` and `roundtrip.py fetch` need `--bundle .hf-upload` for the 13-file list. The new head is `updates[0].sha` in `publish_upload.json`, and the `repos` block keeps the first upload that four other test files cite. `package_model.py`'s directory on Hetzner no longer existed, so the rebuild ran on a copy. The manifest's Hub table had no room for the new files, so a second table follows it. `test_hf_release_summary.py` compared the summary with the head of the first upload and now takes the latest entry of `updates`.
- **Wrong interpreter once.** The first full test run used the Anaconda `python3` (no torch): 13 failures. The suite runs under `.venv/bin/python`.
- **Two Hub users.** The token in the env file belongs to `benauffarth` in this run and the task 3.2 record names `benji1a`. Both are admins of `chelseaai` and the token is the fine-grained one named `chelseaai`.
- **Machine load.** Swap on this Mac was 84 to 91% and load average 6 to 26 during the run. Test timings moved with it; no test failed because of it.

## Verification results

Run by the review after the last commit, 10 December 2026, under `.venv/bin/python`:

- Plan boxes: 5 `[x]`, 0 `[ ]`, 0 `[~]` (`grep` on `docs/hf_meanpool_plan.md`).
- `pytest -q test_hf_*.py` at 11:03 UTC, before the ledger edit in `docs/hf_release_plan.md`: **1,197 passed, 2 skipped in 6 min 0 s**, exit 0. Task 3.1 had reported the same 1,197 passed, 2 skipped.
- `pytest -q` over the whole repository at 11:09 to 11:18 UTC, after the ledger edit (several tests read `docs/hf_release_plan.md`): **3,091 passed, 3 skipped in 8 min 23 s**, exit 0. The wiggum verify step after task 1.2 had 2,994 passed, 3 skipped and 1 failed (the timing test fixed in `64d8024`); the count has grown by the tests of tasks 2.1 to 3.1. Load average was 6 to 12 and swap 85% during the run.
- Fresh read-only Hub read at 11:03 UTC (`release/hf/hub_read.py`, record written to `/tmp`, the committed record is unchanged): model A head `38f452e25cc0`, private, 13 of 13 files match, 14 on the Hub; model B head `816af7efdbbb`, private, 16 of 16; dataset head `5d1f6910af31`, private, 4 of 4; anonymous requests 401 for all six. Same heads as at 10:39.
- Files on disk against the records: `head_mean_pooled.safetensors` 139,904 bytes, SHA-256 `3c78ea8a3bd6...`, equal to the `mean_pooled_head` block of `results.json`; `mean_pooled_example.py` 907 bytes, 15 lines, `2d1db7793e55...`; `publish_upload.json` `updates` holds one entry, head `38f452e25cc0`, 4 changed or new files; `roundtrip_model-qwen_mean_pooled.json` gives last token 181 of 200 and mean-pooled 192 of 200, 0 differing from the stored predictions for both.
- `git status` was clean before this review.

Not verified here: public access to any repository (they are private), the Hetzner token-download route, and a re-run of the model on Hetzner (the disk is below the plan's 5 GB line; the model runs are the records of tasks 1.2 and 2.2).

## Issue ledger

- This repository keeps no issue ledger: no `ISSUES.md`, `TODO.md`, `ROADMAP.md`, `CHANGELOG` or `docs/*issue*` file is tracked, and the plan does not name one. No ledger was created.
- The one tracked entry for this work is the row "Mean-pooled variant of model A" in the table "Waiting for Ben" of `docs/hf_release_plan.md`, answered by the first line of "Decisions by Ben, 10 December 2026". **Closed:** both now say done on 10 December 2026, with the commit range of each task (`239b241` to `2024501`) and the observed result (head `38f452e25cc0`, 13 of 13 files, 181 and 192 of 200 with 0 differing, anonymous 401).
- **Still open, not this run's:** "Go public" (`go` from Ben), the Space `chelseaai/README` text (paired with `go`), the reciprocal link on chelseaai.co.uk, the workshop link in the org card, the token download on Hetzner, and the Hetzner directories above. They were left as written.
- No remote tracker (GitHub or Jira) is named in the plan, so there is nothing to close. The remote is `benman1/deterministic-ai-workshop`; no issue of it is cited.

## Why execution stopped

Complete. All five tasks are `[x]` and the wiggum log records `stop: all tasks complete after iteration 5`. The remaining steps need Ben: `go` for publication and the decision about the Hetzner directories.
