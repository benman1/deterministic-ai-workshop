# Plan: publish the Meridian router and its data on Hugging Face (org `chelseaai`), linked to Chelsea AI Ventures and Sovrana

Written 9 December 2026, rewritten the same evening around the embedding-plus-logistic-head router. An earlier version of this plan covered the Kev-0.8B adapter; Ben dropped it ("I don't want to upload kev"), so it is out of the release. It stays in the research notes (`research/non-autoregressive-decision-models.md` section 11) and in probes 35 and 36.

## Why do this (the case)

The workshop shows that a 33M-parameter embedding model with a logistic-regression head routes 194 of 200 customer messages correctly in 36 ms on CPU, and teaches an airlock for pulling models. Nobody outside the room can load it or check the numbers. A Hugging Face page with the weights, the data, a ten-line loader and the results lets a technical buyer reproduce the result before booking a call. It also gives chelseaai.co.uk and sovrana.ai a link from a high-authority domain. Hugging Face marks those links nofollow, so the return is referral traffic and an entity signal, with no direct ranking transfer. The cards have to earn the click with evidence.

**Problem it answers:** the router exists only as a notebook cell (`01_encoders_and_baseline.ipynb`); the head was never saved as a file. A page needs a file. This also meets the rule that a shipped model's data and weights are stored durably.

## Already exists?

Searched 9 December 2026: this repo (notebook 01 trains and scores the head, probe 41 reuses it; no saved weights, no loader), `~/Dropbox/projects/deterministic_ai/` (only the Kev adapter, dropped), `~/chelsea-ai/src` (no Hugging Face link), Hugging Face (org `chelseaai` created by Ben the same day; whoami lists it with role admin; token `decision-model` has `repo.write` and `repo.content.read` on `chelseaai` and `benji1a`). Embedding model: `BAAI/bge-small-en-v1.5`, licence MIT (Hub API), files include `model.safetensors`. Free plan is enough: 100 GB private storage and best-effort public storage (docs/hub/storage-limits, 9 December 2026).

## What is published

| Repo | Contents |
|---|---|
| Model `chelseaai/meridian-router` | `head.safetensors` (logistic-regression weights over 384-dimension bge-small vectors, plus bias), `config.json` (label order, embedding model and pinned revision, max length), `predict.py` (ten-line loader), `results.json`, card, LICENSE (Apache-2.0), NOTICE (bge-small, MIT) |
| Dataset `chelseaai/meridian-triage` | `meridian_triage.jsonl` (1,200 synthetic messages, 8 routes, splits 800 / 200 / 200 by scenario), card, LICENSE (CC BY 4.0) |
| Space `chelseaai/README` (org card) | `README.md` with `sdk: static` front matter; created public at go-live only |

Not published: the Kev adapter and `Qwen/Qwen3.5-0.8B-Base`. An unmodified copy of Qwen is a mirror that adds nothing; a derived artifact (for example the quantized GGUF files from `gguf_levels/`) is a possible second release.

## Do the benchmarks show it works? (state on 9 December 2026)

For this head the record is thinner than the Kev one was, and four items close the gap in Phase 1.

| Evidence | Value | Source |
|---|---|---|
| Test accuracy, 800 training messages | 194 of 200, 97.0%; Wilson 93.6 to 98.6; cluster bootstrap over the 40 test scenarios 93.0 to 99.5 | notebook 01 |
| Same messages, other encoders | ModernBERT-base 185, LFM2.5-Encoder-230M 185 | notebook 01 |
| Latency, one message, 4 threads | 35.7 ms (p95 44.7) on the Hetzner box; 31 ms on the Intel laptop | probe 36 README footprint table (`probe36_README.md`); laptop: notebook 06 (30.6 ms) and notebook 01 (31.5 ms, p95 99.0; `notebook01_results.txt`) |
| Label budget | 64 labels: 90.2% (mean of 5 draws, range 86.0 to 93.5); 8 per route nearest-anchor 66.4% | probe 41 |
| Leakage | train, calibration and test share no scenario (160 / 40 / 40, intersections 0) | checked 9 December 2026 |

Limits that go into the cards as plain statements: English only; synthetic messages from one generator (Haiku subagents); labels are the generator's intended route and no person has read the test split; 40 clusters of 5 variants, so the effective sample is nearer 40 than 200; one train-test split in the headline figure; no public benchmark (the head is trained on Meridian's eight routes only). Phase 1 adds grouped cross-validation over all 1,200 messages so the headline does not rest on one split.

## Phase 1: Weights, evidence and durable copies

- [x] **1.1 Copy the sources into the repo.** `release/hf/sources/`: `meridian_triage.jsonl`, notebook 01's printed results as text (`notebook01_results.txt`), probe 36 `README.md` (footprint table, which holds the encoder latency row 35.7 ms, p95 44.7) and `analysis.out` (the 194/200 encoder reference line and Kev's own latency; it holds no encoder latency row), probe 41 `results.json`, and `MANIFEST.md` with path, size, SHA-256, origin and date for each. Acceptance: every file in the manifest exists and its hash matches.
  - Done 9 December 2026. Files are named `meridian_triage.jsonl`, `notebook01_results.txt`, `probe36_README.md`, `probe36_analysis.out`, `probe41_results.json`, `MANIFEST.md`. `release/hf/verify_sources.py` checks the manifest (exit 0 with "ok: 5 files"); `test_hf_sources.py` has 10 tests, which failed on the old tree (no `verify_sources` module) and pass now (`.venv/bin/python -m pytest -q test_hf_sources.py`, 10 passed). The four verbatim copies are byte-identical to their origins (`cmp`). `notebook01_results.txt` is made by `release/hf/extract_notebook_results.py` from the notebook's stdout; stderr is left out because it carried a local path. Spot checks on the verifier CLI: real manifest gives rc 0; a manifest with no rows gives rc 1 ("no rows found"); a copy with one byte appended, one file deleted and one stray file gives rc 1 naming all three, and a missing manifest gives rc 1 with a clear message. Citation fix: the plan sent the latency rows to `analysis.out`; they are in the probe 36 README.
- [ ] **1.2 Train and save the router.** `release/hf/train_router.py` embeds with `BAAI/bge-small-en-v1.5` (revision pinned to the commit hash the Hub reports on the run date), fits `LogisticRegression(C=1, max_iter=2000)` on the 800 training messages, fits a temperature on the 200 calibration messages, scores the 200 test messages, and writes `head.safetensors`, `config.json` and `results.json` (accuracy, Wilson interval, cluster bootstrap with seed 0 over test scenarios, macro precision, recall and F1, weakest route, the 8-by-8 confusion matrix, calibration before and after). No pickle or joblib anywhere. Diagnostic test `test_hf_router.py` fails today (script and files do not exist) and passes with 193 to 195 of 200 right, cluster interval low between 0.92 and 0.94 and high between 0.99 and 1.00. Acceptance: `.venv/bin/python -m pytest -q test_hf_router.py` passes and `results.json` prints the real counts.
- [ ] **1.3 Grouped cross-validation.** `release/hf/cv_router.py`: 5-fold cross-validation over all 1,200 messages grouped by `meridian.cluster_ids` (key `route:scenario`: 240 groups of 5 variants, checked 9 December 2026; the bare `scenario` field repeats across routes, so it is the wrong group key), so a scenario's five variants never straddle folds; same embedding and head, prints one flushed line per fold. Acceptance: `results.json` gains `cv` (per-fold accuracy, mean, range, macro-F1); the card quotes it next to the 97.0% single split. If the CV mean is more than 3 points below the single split, the card headline becomes the CV figure.
- [ ] **1.4 Predicted-class baselines.** Add to `results.json` on the same 200 test messages: always the most common route (25 of 200, 12.5%), nearest-anchor with 8 per route (probe 41), and the two encoders' counts from notebook 01, each with its source. Acceptance: a table in `results.json` with a source for each row; no row without one.
- [ ] **1.5 Latency on the packaged loader.** Time `predict.py` (task 2.1), batch of 1, 4 threads, median and p95 over 100 test messages, on this machine; print one line per 10 messages. State the CPU in `results.json`. Acceptance: `results.json` carries `latency_ms` with machine and thread count. The Hetzner figure (35.7 ms) is quoted as measured with the notebook loader, not as this loader's.

## Phase 2: Bundle, cards, guards

- [ ] **2.1 Loader and round trip.** `release/hf/predict.py`: loads `config.json` and `head.safetensors`, embeds with sentence-transformers, returns route and probabilities; about ten lines, safe to paste into the card. Test `test_hf_predict.py`: loading from the built bundle directory (not from the training script's objects) scores the 200 test messages and matches the training script's predictions exactly (same labels on every message). Acceptance: test passes.
- [ ] **2.2 Bundle builder.** `release/hf/build_bundle.py` writes `.hf-bundle/model/`, `.hf-bundle/dataset/` and `.hf-bundle/space/` (gitignored) from the sources, `results.json` and the templates. Every number in a card comes from `results.json`; none is typed into a template. Acceptance: two runs give identical files (equal hashes).
- [ ] **2.3 Cards.** Model card: frontmatter (`license: apache-2.0`, `library_name: sentence-transformers` or `generic` as the Hub accepts, `base_model: BAAI/bge-small-en-v1.5`, `datasets: [chelseaai/meridian-triage]`, `model-index` with the test accuracy); body in this order: what it does in one sentence, the loader snippet, the result table with intervals and baselines, limits as plain facts, how it was trained, licence and NOTICE, "Made by" with `https://www.chelseaai.co.uk/en/case-studies/decision-engine` and `https://www.sovrana.ai`, each tagged `?utm_source=huggingface&utm_medium=model-card&utm_campaign=meridian-router`. Dataset card: provenance (eight Haiku subagents, 17 October 2026), splits by scenario (seed 20261030), labels not checked by a person, clustered-sample warning, from `data/README.md`. Org card: the text Ben reviewed on 9 December 2026 (identity sentence, use cases, "what is here", links with `utm_campaign=org-profile`), with the Sovrana sentence wording confirmed by Ben and the workshop link confirmed to list the workshop. Style: no sentence that points back at the card ("the card says"), no em dashes, no "not X but Y". Acceptance: tasks 2.4 and 2.5 pass.
- [ ] **2.4 Card guard tests** (`test_hf_cards.py`). (a) Frontmatter parses with `huggingface_hub.ModelCard.load` and `DatasetCard.load`. (b) Every figure in a card body appears in `results.json`. (c) Both domains appear with UTM tags. (d) No em dash, en dash or `--` in prose; none of the style list's slop words; no "not X but Y"; no "the card says", "this card" or "the card states". (e) "synthetic" and "no person has read" (or "not been checked by a person") appear in the dataset card, and the model card carries the limits list. (f) No secret-shaped string (`hf_[A-Za-z0-9]{30,}`) in any bundle file. Acceptance: passes on the built bundle, and each test fails when the offending line is injected into a copy of a card.
- [ ] **2.5 Link targets are live.** `release/hf/check_links.py` fetches every URL in the cards and expects 200 after redirects. Acceptance: exit 0. On 9 December 2026 `/en/case-studies/decision-engine`, `/en/training` and `www.sovrana.ai` returned 200; whether `/en/training` lists the workshop is checked here by grepping the fetched page for "private local" or the workshop title, and the org card link is dropped if it does not.

## Phase 3: Upload to private repos and verify

- [ ] **3.1 Preflight.** `release/hf/publish.py --dry-run` reads `HF_TOKEN` from the environment or from `~/chelsea-ai/.env` without printing it, calls whoami and confirms write access to `chelseaai`. Acceptance: prints user, org and `write: yes`, and nothing resembling a token.
- [ ] **3.2 Upload, private.** `create_repo(..., private=True, exist_ok=True)` for the model and the dataset, then `upload_folder`. The org-card Space is not created here. Acceptance: `model_info` and `dataset_info` list every bundle file; both repos report `private: true`.
- [ ] **3.3 Round trip from the Hub.** In a fresh empty directory, `snapshot_download` the private model repo with the token, run `predict.py` on the 200 test messages. Acceptance: identical predictions to the training script on all 200 messages; log saved as `release/hf/roundtrip_hub.log`, one flushed line per 20 messages.

## Phase 4: Records

- [ ] **4.1 Record the release.** Write `docs/hf_release_summary.md` (what went up, repo URLs, hashes, the measured round-trip result, what was left alone), add a dated line to `docs/workplan-private-local-llm-workshop.md`, and add the Hub URLs and weights hash to `release/hf/sources/MANIFEST.md`. Acceptance: all three name the repo URLs and `git log -- release/hf` shows the commits.

## Out of scope (with reasons)

- **Kev adapter and Qwen3.5-0.8B-Base.** Ben dropped Kev; Qwen unmodified is a mirror.
- **A public benchmark.** The head knows eight Meridian routes. Banking77 or CLINC150 would need a new head, which is a different artifact.
- **GPU or large-model runs.** None needed.

## Waiting for Ben (not checkboxes: only a person can do these)

| Item | Why | What to do |
|---|---|---|
| Go public | Publishing is outward-facing and crawlers index it | After task 3.3, say go. Then the repos flip to public and `chelseaai/README` is created public |
| Sovrana wording in the org card | "Sister brand" is my phrase | Give the wording you use |
| Licences | Defaults chosen: Apache-2.0 for the head, CC BY 4.0 for the dataset | Change if you prefer others |
| Reciprocal link on chelseaai.co.uk | Needs that repo's build | Separate change after go-live; say if wanted |

## Launch notes

- Run from `~/deterministic-ai-workshop` (pytest verify, data here). Concurrency is per directory; no live run here on 9 December 2026. Load was about 10 on 4 cores and swap 86% at 20:50: every task is light (a 33M model, seconds to minutes), no Hetzner use.
- Wiggum sweeps untracked files into its commits. The probe 40 to 42 results and `docs/workplan-private-local-llm-workshop.md` are another session's and are committed separately before launch, not bundled into this run.
- Budget: 13 open boxes, so `wiggum execute docs/hf_release_plan.md --background --max-iterations 29`.
