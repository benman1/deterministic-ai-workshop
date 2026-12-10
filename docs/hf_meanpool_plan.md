# Plan: add the mean-pooled head to the Qwen router repo (Hugging Face release, follow-up)

Date: 10 December 2026. Follows `docs/hf_release_plan.md` (21 of 21 tasks done; "Decisions by Ben, 10 December 2026").

## Why

Ben decided that `chelseaai/meridian-router-qwen3.5-0.8b` keeps its one-call last-token head (181 of 200) and also ships the mean-pooled head (192 of 200 test, 1,125 of 1,200 in cross-validation, ahead of the last-token head in all five folds). A buyer who loads the repo should be able to run both and see the 11-message gap for themselves. If we ship this, a visitor can reproduce a 5.5-point better result from the same weights; today the better number is only a row in a table and cannot be run.

Problem answered: the result exists only as a labelled comparison row in `release/hf/qwen/results.json` (`comparison_rows.mean_pooled`); no head file, no loader, no round trip.

## Already exists?

Searched 10 December 2026: `release/hf/qwen/fit_head.py` already fits the mean-pooled head (function `comparison_rows`, row `mean_pooled`, features `mean` in `release/hf/sources/qwen_features.npz`, shape 1,200 x 1,024; the fit is scale-only, no intercept, same as the primary head). `release/hf/qwen/package_model.py` packages the last-token model. `release/hf/roundtrip.py`, `publish.py`, `build_bundle.py`, `check_links.py` exist and are reused. Nothing saves the mean-pooled head or loads it. Task 2.3's bundle builder writes `.hf-bundle/model-qwen/` on Hetzner (`/root/hf-release-scratch`), where only 11 MB of scripts and logs remain after task 3.3 (Hetzner: 7.3 GB free of 38 GB, 80%).

## Rules for this run

- Everything stays private. No repository is made public and the Space `chelseaai/README` is not touched; going public is a separate step that waits for Ben.
- The primary result stays the last-token head. The mean-pooled head is labelled post hoc everywhere it appears (the protocol fixed the primary head before any test message was scored).
- Only the files below change on the Hub; the 3.4 GB `model.safetensors` is not re-uploaded (the hash must be unchanged).
- Qwen3.5 does not run on this Mac (torch 2.2.2, transformers 4.57.6). Forward passes run on Hetzner in `/root/p38-scratch/.venv`. Check `df -h /` there first: stop with `BLOCKED.md` if under 5 GB free, delete nothing.
- Prose rules: no sentence that points back at the card, no "not X but Y".

## Phase 1: the head and its loader

- [ ] **1.1 Save the mean-pooled head and a loader.** Extend `release/hf/qwen/fit_head.py` (or add `release/hf/qwen/fit_mean_head.py` reusing its functions) to write `release/hf/qwen/head_mean_pooled.safetensors` (`coef` folded as `W / sigma`, 8 x 1,024, float64 like `head.safetensors`; no intercept) from the existing `mean` features, with the same C-on-calibration rule and a single test scoring. Write `release/hf/qwen/mean_pooled_example.py`: loads the repo folder with `AutoModel` and `AutoTokenizer`, takes the final-norm hidden state, averages it over the attention mask, multiplies by the head and prints the route; 15 lines at most. Acceptance: `head_mean_pooled.safetensors` exists; recomputing the test predictions from it and `qwen_features.npz` alone gives 192 of 200 (the stored `comparison_rows.mean_pooled` count) with 0 predictions differing from the stored ones; `results.json` gains a `mean_pooled_head` block with the file's SHA-256 and a `post_hoc: true` field; running the fit twice leaves the file byte-identical. Target files: `tests/test_hf_mean_head.py`. Diagnostic test: fails before the file exists. Guard test: the head's `coef` shape, the absence of test rows from the C search, and the count recomputed from the file.
- [ ] **1.2 Run the loader on the real model.** On Hetzner, copy the model-A folder (the Hub copy downloaded on this Mac with the token, as in the earlier `copy` route of `roundtrip.py`; hash-check it against the Hub's list), run `mean_pooled_example.py` on the 200 test messages in fp32. Print one line per 20 messages with the running count. Probe on 5 messages first and state the per-message time and the estimate before the full 200. Acceptance: 192 of 200 right, 0 of 200 differing from the predictions recomputed from `qwen_features.npz` (the features came from the base model, the loader reads the packaged one, so this also proves the packaged backbone equals the base); result in `release/hf/qwen/mean_pooled_check.json` with per-message time and peak memory; the scratch copy on Hetzner is removed at the end and `df -h /` is logged before and after.

## Phase 2: card, bundle, upload

- [ ] **2.1 Card and bundle.** Add a section to `release/hf/cards/model_qwen.md` after the main result: what the mean-pooled head is in one sentence, the three-line loading snippet (`mean_pooled_example.py`), a two-row table (last-token head 181 of 200, CV 1,080 of 1,200; mean-pooled head 192 of 200, CV 1,125 of 1,200, each with its Wilson and cluster interval from `results.json`), and the line that the second head was found after the first result and is post hoc. All numbers come from `results.json` through the card's `{{ ... }}` template syntax, never typed. Rebuild the bundle with `release/hf/build_bundle.py build --only model-qwen` where `package_model.py` already put the directory (Hetzner), adding `head_mean_pooled.safetensors` and `mean_pooled_example.py` to the file list. Acceptance: `.hf-bundle/model-qwen.files.json` lists both new files plus the changed `README.md` and `results.json`; `model.safetensors` has the same SHA-256 as `publish_upload.json` (`268acbe9d89c...`); `release/hf/check_links.py` exits 0; the card guard tests (`tests/test_hf_cards.py` or the existing file that checks the cards, find it with `ls tests | grep hf_`) pass and include a new check that every figure in the new section equals the one in `results.json`.
- [ ] **2.2 Upload to the private repo and round trip.** `release/hf/publish.py --upload --only model-qwen`; the Hub must report the repository still private, the weights unchanged and the four changed or new files with the expected hashes. Then `release/hf/roundtrip.py fetch` into an empty folder and run both heads from that download: the last-token predictions still match the stored ones on all 200 messages (181 of 200), and `mean_pooled_example.py` gives 192 of 200. Acceptance: `release/hf/publish_upload.json` updated with the new head commit; `release/hf/roundtrip_model-qwen_mean_pooled.json` shows 0 of 200 differing for both heads; an anonymous request to the repository answers 401; `df -h /` on Hetzner logged before and after and the scratch folders removed.

## Phase 3: records

- [ ] **3.1 Record.** Update `docs/hf_release_summary.md` (new head commit of model A, the two new files with size and SHA-256, the 192 of 200 result labelled post hoc, round-trip result), `release/hf/sources/MANIFEST.md` (the Hub table row for model A and the two file hashes) and the "Decisions by Ben" block in `docs/hf_release_plan.md` (mark the mean-pooled decision done with the date). Acceptance: `tests/test_hf_release_summary.py` passes with the new figures included; `git log -- release/hf` shows the commits.

## Waiting for Ben (not checkboxes)

| Item | Why | What to do |
|---|---|---|
| Go public | Flips three repositories and replaces the public Space text in one step; crawlers index the result | Say `go` after this run |
