# Execution summary: publish two Meridian routers on Hugging Face

Plan: `docs/hf_release_plan.md`. Run: `wiggum execute docs/hf_release_plan.md`, 9 December 2026 21:12 to 10 December 2026 05:03 (`docs/hf_release_plan.log`). Execution stopped because: complete. The log ends with `stop: all tasks complete after iteration 18`, and the plan has 21 boxes, 21 `[x]`, 0 `[ ]`, 0 `[~]`.

"Complete" covers the plan's phases 1 to 4: weights, evidence, packaging, private upload, round trip and records. The plan stops before publication. All three Hub repositories are **private** and nothing is public until Ben says `go`. The record of what went up, with every URL, head commit and file hash, is `docs/hf_release_summary.md` (task 4.1). This file does not repeat it.

## What was implemented

| Phase | Tasks | Result |
|---|---|---|
| 1 Weights, evidence | 1.1 to 1.10 | The bge-small head is trained and saved (194 of 200 test messages, 97.0%). The Qwen probe protocol was committed before the features were extracted. The Qwen3.5-0.8B-Base last-token head scored 181 of 200 (90.5%), against a pre-registered prediction of 182 (range 170 to 192), so the prediction held. Grouped 5-fold CV, a sourced baselines table, an int8 probe (165 of 200, so none is published), a Qwen3-Embedding-0.6B row (187) and small-decoder rows (Qwen3-0.6B-Base 188, granite-4.0-350m 185, SmolLM2-360M 173) are in the `results.json` files. |
| 2 Packaging, cards, guards | 2.1 to 2.7 | Model A loads as one `AutoModelForSequenceClassification` call and model B as one `SentenceTransformer`. The bundle builder writes four upload folders. Cards, a guard test file for them (110 tests in `test_hf_cards.py`) and a link checker exist. Latency on the packaged models: model A 649.1 ms median (Hetzner, fp32), model B 35.1 ms (Hetzner) and 39.0 ms (this Mac). |
| 3 Private upload, round trip | 3.1 to 3.3 | `chelseaai` write access confirmed. Three private repositories created (two models, one dataset) and verified file by file against the Hub. A second run changed nothing. A round trip from the private repositories reproduced the stored labels on all 200 test messages for both models (0 labels differ; largest logit difference 5.53e-06 for A and 1.31e-06 for B, limit 1e-3). |
| 4 Records | 4.1 | `docs/hf_release_summary.md`, a dated line in `docs/workplan-private-local-llm-workshop.md`, and the Hub table in `release/hf/sources/MANIFEST.md`, with 14 tests that tie the three to the stored records. |

Commits: 158 after `8b575c4`, the commit of task 1.1 that landed before the run, from `4df4d59` (9 December 21:20) to `1ce042a` (10 December 04:56). 113 of them touch `release/hf`. The per-task commit table is in `docs/hf_release_summary.md`, and `git log --oneline -- release/hf` lists them.

## What was deferred

Nothing in the plan was dropped. Everything below waits for a decision only Ben can make; each row is in the plan's table "Waiting for Ben".

- **Go public.** All three repositories stay private. Flipping them, and updating the Space, is the `go` step.
- **The org Space `chelseaai/README` already exists and is public.** The plan said the run would create it. The Hub shows it created at 21:07 UTC on 9 December by `benji1a`, with a 1,610-byte `README.md` that lists a model that does not exist (`chelseaai/meridian-router`) and links to the private dataset. The run left it unchanged. The bundled card is `release/hf/cards/space.md`.
- **Sovrana wording, licences, the workshop link.** The org card has no Sovrana sentence and no workshop link. `chelseaai.co.uk/en/training` does not list the workshop (task 2.6). Licence defaults are Apache-2.0 for model A, MIT notice for model B and CC BY 4.0 for the dataset.
- **Model A variants.** Mean-pooled features beat the last-token head in all five CV folds (1,125 against 1,080 of 1,200; single split 192 against 181). Qwen3-0.6B-Base (188) and granite-4.0-350m (185) scored above model A's 181 on the single split, with overlapping intervals. Neither is packaged, because the protocol fixed model A as written before the run.
- **A download on Hetzner with a token of its own.** Model A took the `copy` route (downloaded on this Mac, hashed, copied, loaded on Hetzner), so no credential was sent. That one route was not tested.
- **A reciprocal link on chelseaai.co.uk.** Separate change after go-live.

## Issues encountered

- **Stale facts in the plan, corrected in place with dated notes.** The Hetzner disk floor (8 GB, corrected to 4 GB when 7.4 GB were free), the Qwen3.5 score bias, the features file name, a bf16 claim, the notebook 06 floor (-4.5 corrected to -3.0) and the org's name on the Hub (`chelseaai`, an earlier note said `decision-model`).
- **The Space statement was wrong** (see above); found by task 4.1 and recorded as a question for Ben.
- **Tasks 1.8 to 1.10 were added during the run** (int8 probe, embedding row, decoder rows), each with its stop rule committed before its run. The iteration cap was set when 11 boxes were open and the run still finished at iteration 18 of 37.
- **Local environment.** This Mac's `.venv` (transformers 4.57.6, torch 2.2.2) cannot load Qwen3.5, so all Qwen work ran on Hetzner (`/root/p38-scratch/.venv`, transformers 5.27.0). Swap on this Mac was 91% at the start. LFM2.5-350M-Base was skipped because its tokenizer class did not load.
- **Hetzner disk.** 5.7 GB free at the start; 7.4 GB free (80% used) after task 3.3 removed model A's 3.43 GB scratch copy. 11 MB of scripts and logs remain in `/root/hf-release-scratch`.

## Verification results

Run on 10 December 2026 at the end of the run, with load average 12 and swap 6.6 of 8 GB used:

- `release/hf/verify_sources.py`: `ok: 23 files match` the manifest, with the Hub table present.
- `pytest -q test_hf_release_summary.py test_hf_sources.py test_hf_cards.py test_hf_publish.py test_hf_publish_upload.py test_hf_roundtrip.py test_hf_links.py`: 334 passed, 2 skipped in 10.5 s.
- `pytest -q test_hf_*.py` (all 21 files): 1,025 passed, 2 skipped in 244.3 s, exit 0 (the same 1,011 plus the 14 `test_hf_release_summary.py` tests; the 2 skips are the same as before task 3.3).
- Plan boxes: 21 `[x]`, 0 `[ ]`, 0 `[~]`. `git status` was clean before this summary was written.
- Hub state as read by task 4.1: all three repositories `private: True`, heads `1b154c226234`, `816af7efdbbb` and `5d1f6910af31`, anonymous requests answer 401. Hub state was not re-read for this summary. Update, 10 December 2026: model A's head is now `38f452e25cc0` with 13 files, after the mean-pooled head went up (`docs/hf_meanpool_plan.md`); the other two heads are as listed. All three were read again at 10:39 UTC: private, every listed file matching, anonymous requests 401 (`release/hf/hub_read_after_meanpool.json`).
- Not verified: public access to any repository (they are private), and the Hetzner token-download route.

## Issue ledger

- This repository keeps no issue ledger. A search found no `ISSUES.md`, `TODO.md`, `ROADMAP.md`, `CHANGELOG` or `docs/*issue*` file among tracked files, and neither the plan nor `README.md` names one. No ledger was created and no entry was backfilled.
- Closed: none. Open: none in a ledger. The open decisions live in the plan's table "Waiting for Ben" and are listed under "What was deferred" above. They were left as written.
- `docs/workplan-private-local-llm-workshop.md` holds one dated line for this release, written by task 4.1. It is a workplan note and was not changed.
- No remote tracker (GitHub or Jira) is named in the plan, so there is nothing to close.

## Why execution stopped

Complete. Every plan task is `[x]` and the wiggum log records `stop: all tasks complete after iteration 18`. The remaining work needs Ben: the `go` for publication and the decisions above.
