# Plan: publish two Meridian routers on Hugging Face (org `chelseaai`), linked to Chelsea AI Ventures and Sovrana

Written 9 December 2026, rewritten twice the same evening. History: the first version published the Kev adapter (dropped by Ben). The second published only a bge-small head and left out Qwen (wrong: Ben asked for a Qwen model and an embedding model). This version publishes two models:

1. **`chelseaai/meridian-router-qwen3.5-0.8b`**: `Qwen/Qwen3.5-0.8B-Base` with a trained 8-way classification head, in one repository that loads with a single `AutoModelForSequenceClassification.from_pretrained` call. The backbone weights are Qwen's, unmodified; only the new `score` layer is ours.
2. **`chelseaai/meridian-router-bge-small`**: `BAAI/bge-small-en-v1.5` with a logistic-regression head, in one repository that loads as one `SentenceTransformer` and returns eight logits.

Plus the dataset `chelseaai/meridian-triage` and the org card (a public static Space `chelseaai/README`).

## Why do this (the case)

The workshop shows that small models with a logistic head route customer messages accurately on CPU, and teaches an airlock for pulling models. Nobody outside the room can load them or check the numbers. A Hugging Face page with weights, data, a loader and results lets a technical buyer reproduce the result before booking a call, and gives chelseaai.co.uk and sovrana.ai a link from a high-authority domain. Hugging Face marks those links nofollow, so the return is referral traffic and an entity signal, with no direct ranking transfer; the cards earn the click with evidence.

**Problem it answers:** no head was ever saved as a file (notebook cells only), the only stored model artifact was the Kev adapter, and there is no Qwen3.5 head result at all. A page needs files and numbers.

## Already exists?

Searched 9 December 2026: this repo, the Dropbox book directory, `~/chelsea-ai/src`, and Hugging Face. Org `chelseaai` exists (whoami: admin; token `decision-model` has `repo.write` and `repo.content.read` on `chelseaai` and `benji1a`). Free plan: 100 GB private, best-effort public storage (docs/hub/storage-limits). Licences read on the Hub: Qwen3.5-0.8B-Base Apache-2.0; bge-small-en-v1.5 MIT; ModernBERT-base Apache-2.0; LFM2.5-Encoder-230M "other" (not published). `transformers` main has `Qwen3_5ForSequenceClassification` (last-token pooling, a `score` linear layer). This repo's `.venv` has transformers 4.57.6 and torch 2.2.2 (Intel Mac), which cannot load Qwen3.5; Kev ran on Hetzner under a newer stack. Task 1.1 (sources copied, manifest verified) landed in commit `8b575c4` before the 9 December rewrite; it is still valid.

## Workshop inventory: what is measured, what is not

All on the 200 Meridian test messages (40 scenarios of 5 variants, split by scenario, no leakage) unless noted.

| Model or setup | Result | Source | Used for |
|---|---|---|---|
| bge-small + logistic head, 800 labels | 194 of 200, 97.0% (Wilson 93.6 to 98.6; cluster 93.0 to 99.5); 36 ms CPU (Hetzner) | notebooks 01, 06; probe 36 | model B headline |
| bge-small head, same | ECE 0.44 raw, 0.04 after temperature; conformal at 2% error: 98.5% coverage, 8.5% escalated | notebook 03, 11 | model B card |
| bge-small head, int8 build | 95.0% vs 97.0% fp32 (difference -2.0, interval -4.5 to 0.0), slower on this CPU | notebook 06 | model B limits |
| bge-small head, word-substitution attack | label flipped on 67% of 180 attacked messages (Wilson 59.5 to 73.1) | notebook 09 | model B limits |
| bge-small head, 64 labels | 90.2% (mean of 5 draws, range 86.0 to 93.5) | probe 41 | model B card |
| ModernBERT-base, LFM2.5-Encoder-230M heads | 185 each (92.5%) | notebook 01 | comparison rows |
| multilingual-e5-small + linear head on MASSIVE (5 languages, 60 intents, 500 test each) | 84.0 to 86.6% | probe 38 | one context sentence, labelled as a different task |
| Qwen3-1.7B generative, Q4 GGUF | 152 of 200, 76.0% | `RESULTS_gguf_levels.md` | comparison row |
| Qwen3-0.6B generative | 38.0 to 41.0% | same | comparison row |
| Kev-0.8B (Qwen3.5-0.8B-Base plus LoRA and pointer head), tuned on 800 messages | 185 of 200, 92.5% | probe 36 | comparison row (not published) |
| **Qwen3.5-0.8B-Base frozen, last-token features plus logistic head** | **not measured** | none | model A: new probe, tasks 1.5 to 1.7 |

So model B is well covered. Model A has no number yet; the probe produces it, and the plan publishes whatever it measures, with the comparison rows beside it. Pre-registered in `PROTOCOL.md` before the run (task 1.5) so that the result is not selected after seeing it.

Limits that go into the cards as plain statements: English only; synthetic messages from one generator (Haiku subagents); labels are the generator's intended route and no person has read the test split; 40 clusters of 5 variants, so the effective sample is nearer 40 than 200; the heads know only Meridian's eight routes; no public benchmark of these heads.

## Phase 1: Weights, evidence, durable copies

- [x] **1.1 Copy the sources into the repo.** `release/hf/sources/` with `MANIFEST.md` (path, size, SHA-256, origin, date). Landed in `8b575c4`. Acceptance: every manifest file exists and its hash matches.
- [ ] **1.2 Train and save the bge-small head.** `release/hf/train_router.py` embeds with `BAAI/bge-small-en-v1.5` (revision pinned to the commit the Hub reports on the run date), fits `LogisticRegression(max_iter=2000)` on the 800 training messages with C chosen on the 200 calibration messages from {0.1, 1, 10, 100} (notebook 01 used C=1), fits a temperature on the calibration messages, scores the 200 test messages, and writes `release/hf/bge/results.json` (accuracy, Wilson, cluster bootstrap with seed 0 over test scenarios, macro precision, recall and F1, weakest route, confusion matrix, ECE and NLL before and after) and the head arrays. No pickle or joblib anywhere. Diagnostic test `test_hf_bge.py` fails today (nothing exists) and passes with 193 to 195 of 200 right and cluster interval low between 0.92 and 0.94, high between 0.99 and 1.00. Acceptance: that test passes and `results.json` shows the real counts.
- [ ] **1.3 Grouped cross-validation for bge-small.** `release/hf/cv_router.py`: 5-fold over all 1,200 messages grouped by scenario, one flushed line per fold. Acceptance: `results.json` gains `cv` (per-fold accuracy, mean, range, macro-F1). If the CV mean is more than 3 points below the single split, the card headline is the CV figure.
- [ ] **1.4 Baselines table with sources.** `results.json` of both models carries the inventory rows above (counts, intervals, source file and line) plus always-most-common-route (25 of 200, 12.5%). Acceptance: no row without a source path that exists.
- [ ] **1.5 Write the Qwen probe protocol before running it.** `release/hf/qwen/PROTOCOL.md`: question (does a frozen Qwen3.5-0.8B-Base with a last-token logistic head route Meridian messages, and at what cost), design (features from `Qwen3_5ForSequenceClassification`'s pooling position, i.e. the final-norm hidden state of the last non-pad token; bf16; max length 256; 800 train, 200 calibration, 200 test; C chosen on calibration only; mean-pooled features reported as a labelled comparison, never used for the packaged model), a numeric prediction (state one, e.g. "between 85% and 96%"), the stop rules (below), and what is reported either way. Acceptance: file committed before any feature extraction starts (`git log` order shows it).
- [ ] **1.6 Extract Qwen features on Hetzner.** First `ssh hetzner-server 'df -h /; free -g; nproc'` and `sysctl vm.swapusage` here; this needs about 4 GB of disk (1.75 GB bf16 weights in the Hub cache plus 1.75 GB for the packaged copy later is task 2.1's cost) and 3 GB RAM. If free disk is under 8 GB, do not delete anything: write the blocker (numbers and what would free space) to `release/hf/qwen/BLOCKED.md`, check the `hetzner-cleanup` skill's survey and dry run, and stop. Probe first: install or locate an environment where `Qwen3_5ForSequenceClassification` imports (the Kev environment under the Hetzner home is the first place to look), time one forward pass, extract 10 messages, print shapes and the time. Estimate the full cost (1,200 messages) from that timing and write it to the log before starting; stop by PID if the first 50 messages take more than twice the estimate. Then extract all 1,200 with one flushed line per 50 messages (count, running time, feature norm). Save `features.npz` (1,200 x 1,024 float32, about 5 MB) into `release/hf/sources/`. Remove scratch and the Hub cache copy afterwards and report disk before and after. Acceptance: `features.npz` has shape (1200, 1024) with no NaN, the log has the timing line and per-50 lines, disk is back within 0.5 GB of where it started.
- [ ] **1.7 Fit and score the Qwen head.** `release/hf/qwen/fit_head.py` on the saved features (any machine): same procedure as task 1.2 (C on calibration, temperature on calibration, test once), plus grouped 5-fold CV as in task 1.3, plus the mean-pooled comparison row. Writes `release/hf/qwen/results.json`. Acceptance: counts, Wilson and cluster intervals, macro-F1, weakest route and confusion matrix present; the number is compared with the pre-registered prediction in one sentence in `results.json` (`prediction_held: true/false`).

## Phase 2: Packaging, cards, guards

- [ ] **2.1 Package model A as one model.** On Hetzner: build `Qwen3_5ForSequenceClassification` with `num_labels=8` and `id2label`, load the Qwen backbone weights, set `score.weight` and `score.bias` from the fitted head with the feature standardizer folded in (`W' = W / sigma`, `b' = b - sum(W * mu / sigma)`), `save_pretrained(safe_serialization=True)`. Check: logits from the saved model equal sklearn's `decision_function` on the 200 test messages to within 1e-3, and `AutoModelForSequenceClassification.from_pretrained(<dir>)` in a fresh process predicts the same label as the fitting script on all 200. Remove the scratch copy after the upload in task 3.2. Acceptance: that comparison is logged (`release/hf/qwen/package_check.log`, one flushed line per 20 messages) with zero label disagreements. If the Qwen3.5 sequence-classification class cannot load the checkpoint, fall back to `Qwen3_5TextForSequenceClassification`, and if that fails too, ship the base weights beside `score.safetensors` and a `predict.py`, and say so in the card.
- [ ] **2.2 Package model B as one model.** Build a `SentenceTransformer` with modules Transformer, Pooling (CLS), Normalize, Dense(384 to 8, identity activation) holding the fitted head; `save()` it. Check as in task 2.1 on the 200 test messages. If the Dense module cannot carry the folded head exactly, ship `head.safetensors` and a ten-line `predict.py` instead. Acceptance: zero label disagreements with the fitting script, run in a fresh process from the saved directory.
- [ ] **2.3 Bundle builder.** `release/hf/build_bundle.py` writes `.hf-bundle/model-qwen/` (copied from task 2.1's directory over ssh or from the Hetzner scratch path recorded in the log), `.hf-bundle/model-bge/`, `.hf-bundle/dataset/` and `.hf-bundle/space/` (gitignored). Every number in a card comes from a `results.json`. Acceptance: two builds give identical card files (equal hashes).
- [ ] **2.4 Cards.** Model cards (one per model): frontmatter (licence, `base_model`, `datasets: [chelseaai/meridian-triage]`, `pipeline_tag: text-classification`, `model-index`), then in this order: what it does in one sentence; a three-line loading snippet; the result table with Wilson and cluster intervals, the CV figure, and the baselines (the other model, the encoders, Qwen3 generative, Kev as a labelled unpublished comparison); the limits as plain facts; how it was trained (data, split, C, temperature, seed); latency with machine and threads; licence and NOTICE (Qwen Apache-2.0 for model A, bge-small MIT for model B); "Made by" with `https://www.chelseaai.co.uk/en/case-studies/decision-engine` and `https://www.sovrana.ai`, each tagged `?utm_source=huggingface&utm_medium=model-card&utm_campaign=meridian-router`. Dataset card: provenance (eight Haiku subagents, 17 October 2026), splits by scenario (seed 20261030), labels not checked by a person, clustered-sample warning. Org card: the text Ben reviewed on 9 December 2026 with "What is here" listing both models and the dataset, `utm_campaign=org-profile`, the Sovrana sentence in the wording Ben gives, and the workshop link only if task 2.6 confirms the page lists the workshop. Style: no sentence that points back at the card, no em dashes, no "not X but Y", no appositive asides. Acceptance: tasks 2.5 and 2.6 pass.
- [ ] **2.5 Card guard tests** (`test_hf_cards.py`). (a) Frontmatter parses with `ModelCard.load` and `DatasetCard.load`. (b) Every figure in a card body appears in a `results.json`. (c) Both domains appear with UTM tags in each model card. (d) No em dash, en dash or `--` in prose; none of the style list's slop words; no "not X but Y"; no "the card says", "this card" or "the card states". (e) The dataset card says "synthetic" and that labels are not checked by a person; each model card carries the limits list. (f) No secret-shaped string (`hf_[A-Za-z0-9]{30,}`) in any bundle file. (g) Neither model card claims a result for any dataset other than Meridian. Acceptance: passes on the built bundle, and each test fails when the offending line is injected into a copy of a card.
- [ ] **2.6 Link targets are live.** `release/hf/check_links.py` fetches every URL in the cards and expects 200 after redirects; for `/en/training` it also greps the page for the workshop title. Acceptance: exit 0. On 9 December 2026 `/en/case-studies/decision-engine`, `/en/training` and `www.sovrana.ai` returned 200.
- [ ] **2.7 Latency on the packaged models.** Batch of 1, 4 threads, median and p95 over 100 test messages, one flushed line per 10: model B on this machine and on Hetzner, model A on Hetzner. Acceptance: each `results.json` carries `latency_ms` with machine, thread count and dtype.

## Phase 3: Upload to private repos and verify

- [ ] **3.1 Preflight.** `release/hf/publish.py --dry-run` reads `HF_TOKEN` from the environment or from `~/chelsea-ai/.env` without printing it, calls whoami and confirms write access to `chelseaai`. Acceptance: prints user, org and `write: yes`, and nothing resembling a token.
- [ ] **3.2 Upload, private.** `create_repo(..., private=True, exist_ok=True)` for the two models and the dataset, then `upload_folder` (model A is about 1.8 GB, so upload from Hetzner or over a stable connection, and log progress). The org-card Space is not created here. Acceptance: `model_info` and `dataset_info` list every bundle file; all three repos report `private: true`.
- [ ] **3.3 Round trip from the Hub.** In a fresh empty directory per model, load from the private repo with the token (`AutoModelForSequenceClassification` for A on Hetzner, `SentenceTransformer` for B) and predict the 200 test messages. Acceptance: identical predictions to the fitting scripts on all 200, logs saved under `release/hf/`, one flushed line per 20 messages. Scratch removed afterwards, disk reported.

## Phase 4: Records

- [ ] **4.1 Record the release.** Write `docs/hf_release_summary.md` (what went up, URLs, hashes, the Qwen probe result against its prediction, round-trip results, what was left alone), add a dated line to `docs/workplan-private-local-llm-workshop.md`, add the Hub URLs and weight hashes to `release/hf/sources/MANIFEST.md`. Acceptance: all three name the repo URLs and `git log -- release/hf` shows the commits.

## Stop rules and what is reported either way

- Model A is published with whatever the probe measures, even if it trails model B, because Ben asked for it and the comparison is the point. The card says where it ranks.
- Stop and write a blocker, with no deletes, if Hetzner has under 8 GB free disk or the Qwen3.5 class cannot be imported anywhere.
- Stop by PID if a long step runs past twice its timed estimate.

## Out of scope (with reasons)

- **The Kev adapter.** Ben dropped it. It appears only as a labelled comparison row.
- **LFM2.5-Encoder-230M and ModernBERT heads as published models.** Their numbers are comparison rows; LFM2.5's licence is "other" and was not read.
- **A public benchmark of these heads.** They know eight Meridian routes; a new head would be a new artifact. Probe 38's MASSIVE result belongs to a different encoder and task and appears as one labelled sentence.

## Waiting for Ben (not checkboxes: only a person can do these)

| Item | Why | What to do |
|---|---|---|
| Go public | Publishing is outward-facing and crawlers index it | After task 3.3, say go. Then the repos flip to public and `chelseaai/README` is created public |
| Sovrana wording | "Sister brand" was my phrase | Give the wording you use |
| Licences | Defaults: Apache-2.0 for model A's head and the packaged repo, MIT NOTICE kept for model B, CC BY 4.0 for the dataset | Change if you prefer others |
| Hetzner disk | 85% full on 9 December 2026; task 1.6 needs about 4 GB | If task 1.6 reports a blocker, say which cleanup you approve |
| Reciprocal link on chelseaai.co.uk | Needs that repo's build | Separate change after go-live; say if wanted |

## Launch notes

- Run from `~/deterministic-ai-workshop` (pytest verify, data here). Concurrency is per directory; the earlier run in this directory was killed by wiggum's own `kill` command at 1 of 14 tasks and left the tree clean. No other run here.
- Swap on this Mac was 91% at 21:12. Tasks 1.2 to 1.4 and 2.2 load a 33M model (about 0.5 GB). Hetzner has 7 GB RAM; model A in bf16 needs about 2 GB.
- Diagnostic, 9 December 2026 21:25 (all read or run, none inferred): task 1.1 verified (`verify_sources.py` ok for 5 files, `test_hf_sources.py` 10 passed). Tasks 1.2 to 4.1 have none of their deliverables on disk (checked each named path). Facts for the open tasks: (a) the Hub reports `BAAI/bge-small-en-v1.5` at `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, which is also the snapshot in this Mac's cache, and `Qwen/Qwen3.5-0.8B-Base` at `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`; (b) this Mac's `.venv` has transformers 4.57.6, scikit-learn 1.8.0 and sentence-transformers 3.4.1, enough for tasks 1.2, 1.3 and 2.2; (c) on Hetzner `/root/p38-scratch/.venv` (python 3.12) imports `Qwen3_5ForSequenceClassification` (transformers 5.27.0, torch 2.15.0+cpu, scikit-learn 1.9.1, sentence-transformers 6.3.0), and no Qwen weights are in its Hub cache (471 MB, e5-small only), so task 1.6 downloads 1.75 GB; (d) Hetzner has 5.7 GB free of 38 GB, which is under task 1.6's 8 GB floor, so task 1.6 will write `BLOCKED.md` unless Ben approves a cleanup or a lower floor; (e) `docs/workplan-private-local-llm-workshop.md` is a 0-byte file at HEAD (committed empty in `1021200`), so task 4.1's dated line goes into an empty file.
- 17 open boxes: `wiggum execute docs/hf_release_plan.md --background --max-iterations 37`.
