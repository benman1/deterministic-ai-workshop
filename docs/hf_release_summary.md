# Release summary: two Meridian routers and their data on Hugging Face

Date: 10 December 2026. Plan: `docs/hf_release_plan.md`. Tasks 1.1 to 3.3 (20 tasks) are done; this record is task 4.1. Model A was changed afterwards by `docs/hf_meanpool_plan.md`. That plan adds a second head fitted on mean-pooled features (post hoc). Task 3.1 of that plan brought this record up to date, and the sections below give the state after that change.

We want a technical buyer to load our two small routers and check their numbers before booking a call. Both models, the 1,200-message dataset and a record of every check are now on the Hub in the org `chelseaai`, all three repositories **private**. Nothing is public until Ben says `go`. A round trip from the private repositories reproduces the stored predictions on all 200 test messages for both models. Model A also carries a second head on mean-pooled features: 192 of 200 test messages right, found after the first result and labelled post hoc. The same round trip reproduces it.

## What went up

Read from the Hub on 10 December 2026 at 10:39 UTC with the org token (`release/hf/hub_read.py`, record `release/hf/hub_read_after_meanpool.json`, after the mean-pooled head went up): all three report `private: True`, the heads below and every listed file with its listed size and hash. An anonymous request to each repository's API page and to its `README.md` answers 401 (6 of 6).

| Repository | URL | Head commit on the Hub | Files | Bytes |
|---|---|---|---|---|
| Model A, `Qwen/Qwen3.5-0.8B-Base` plus an 8-way head | https://huggingface.co/chelseaai/meridian-router-qwen3.5-0.8b | `38f452e25cc074425de64ba2dee2eb9fb31ec4ea` | 13 | 3,432,747,748 |
| Model B, `BAAI/bge-small-en-v1.5` plus a logistic head | https://huggingface.co/chelseaai/meridian-router-bge-small | `816af7efdbbbbb2a54b973f39a78692e416044e6` | 16 | 134,479,085 |
| Dataset, 1,200 synthetic messages | https://huggingface.co/datasets/chelseaai/meridian-triage | `5d1f6910af31c292f4147b4590392f873a1b05ef` | 4 | 356,168 |

The Hub adds a `.gitattributes` file of its own to each repository (1,689, 1,519 and 2,504 bytes), so it lists 14, 17 and 5 files. Model A's head before the mean-pooled head was `1b154c226234295fd1d31870dab7d8ec15961043` (11 files, 3,432,594,965 bytes, the first upload of task 3.2). The new commit changed `README.md` and `results.json` and added `head_mean_pooled.safetensors` and `mean_pooled_example.py`. `model.safetensors` was not uploaded again. Each file below was compared on the Hub: a large or binary file by the SHA-256 the Hub keeps, any other file by its git blob id. The hashes are those of `release/hf/publish_upload.json`: its `repos` block for model B, the dataset and the first upload of model A, and its `updates` list for the four files of model A that the mean-pooled head changed or added. The two weights hashes are also in `release/hf/sources/MANIFEST.md`.

Weights of model A (`model.safetensors`, 3,412,035,064 bytes): `268acbe9d89c90fc7ed9688e857efe9a5e94ae6b564c8c9e94b111125f13cd4f`.
Weights of model B (`model.safetensors`, 133,462,128 bytes): `ea1d11a3f23d14fe09fc1826fc7944e89c09a634d2217d57a21dd136805ee3e8`.

### Model A files

| File | Bytes | SHA-256 |
|---|---|---|
| `LICENSE` | 11,343 | `50cbab8a892c5f2993b8c7351a99182507472def3b1374558308605d99b86b32` |
| `NOTICE` | 1,158 | `bb80863c27b35dea6c1b620d1ed47cf9cca83df0f5c4a762403a8ca2be4a0192` |
| `README.md` | 12,925 | `0b24dcbcf97234af718f469fa11599dc0f781ddab053ec476d6f55e5bb0e408d` |
| `chat_template.jinja` | 7,755 | `273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80` |
| `config.json` | 3,158 | `fbf4995567df8acab53c2ac77adb8f59aa561257a510421ef392ccbf821ef53f` |
| `head_mean_pooled.safetensors` | 139,904 | `3c78ea8a3bd68e5ff689f7beec9a0c72dfb2a566f12fd12e2cd8d7c2bdf391ba` |
| `mean_pooled_example.py` | 907 | `2d1db7793e55cad08fb4dc308f78db06c8f52cd72c4c58b592dcb7f7eaddaf1c` |
| `model.safetensors` | 3,412,035,064 | `268acbe9d89c90fc7ed9688e857efe9a5e94ae6b564c8c9e94b111125f13cd4f` |
| `results.json` | 122,544 | `8630ccc7b9882549e769b0d168dde69b2940aaf0b1fd0e99784ecc5c6babe9ce` |
| `results_intervals.png` | 266,680 | `e3b77ca310595758093009771edddb6feff6405679b948ba2a1602fc5ab43166` |
| `results_quantization.png` | 155,502 | `4ef3c5a7af0763ecc642659ce1b41be81f75ff4702a703d5eeecbe119ccc1d69` |
| `tokenizer.json` | 19,989,339 | `a5cd9732badce41de57e6efce8302930ded1c1188c5f81feb2bd6c24c4a1941f` |
| `tokenizer_config.json` | 1,469 | `20b487e1f89ac8b41e43b9d765cff6b7dea5e5ea871accdf1a1aba9357b8f393` |

### Model B files

| File | Bytes | SHA-256 |
|---|---|---|
| `1_Pooling/config.json` | 296 | `83eeb6d0c128b377a452f121f8c5a19bbbf9322092a87b856ef782f4ad2326b9` |
| `3_Dense/config.json` | 112 | `c1cb192fc60a5ef2333650e7770d2f3c6e0267e3cddce903503ed5e9ae7fa174` |
| `3_Dense/model.safetensors` | 12,472 | `22aa3e3f38e4187ff3634e02efc8c50800ff72a80aed0c5ea98a32075982c8d1` |
| `LICENSE` | 1,065 | `587a673933425dbc36ec61268d3b954051b2d3ef3c9b322ede357976055ffdd5` |
| `NOTICE` | 841 | `a2e424f00bfa974f4634ee3cdf21f14b86c857731828b31506044013d52893d3` |
| `README.md` | 8,310 | `42f353fc435b39736e9ff0252fe126e16cbace7d08c0960595267760462e9105` |
| `config.json` | 655 | `98fad585a266cd31954a97923401d745e971044cceb8edafde041057526980a4` |
| `config_sentence_transformers.json` | 199 | `e52bef736d5a67aa1f6fa6d990f4e0079bb386198625b50c0fe9e9fc209ef1ef` |
| `model.safetensors` | 133,462,128 | `ea1d11a3f23d14fe09fc1826fc7944e89c09a634d2217d57a21dd136805ee3e8` |
| `modules.json` | 461 | `8e1de0bf7ad142792eb47f1ea1da9e3379b441dcc3deb9d44c022355701bcab6` |
| `results.json` | 47,622 | `ba0c86c12fd958893ae20fee485955e0c71d4413cd2c8549bbf9fb5df239526e` |
| `sentence_bert_config.json` | 53 | `fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7` |
| `special_tokens_map.json` | 695 | `5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a` |
| `tokenizer.json` | 711,396 | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |
| `tokenizer_config.json` | 1,272 | `01e2fc65801ab61a1bd8ce768d2fb1a95fb6fba9e24c6ee7592b47edbcdab3d5` |
| `vocab.txt` | 231,508 | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |

### Dataset files

| File | Bytes | SHA-256 |
|---|---|---|
| `README.md` | 3,563 | `83d4346fd417aec6508a5bc160855ebaa4b02b8f4062555d2f4f18e283d8ac2f` |
| `calibration.jsonl` | 59,772 | `6c37606f4e36d90f32afdf31963566551266f60893b7dc3ac5afb2ed1dad0e77` |
| `test.jsonl` | 58,453 | `04b0113b9f560963434bdb3f3a93ae117e2d8cb199a0473897cadd5f00ae13c3` |
| `train.jsonl` | 234,380 | `17c2b1692db47b015dc582bb9c87289aadbd02e59b3b63596e75d64ed9082e6e` |

## Results the cards carry

All figures are on the 200 test messages (40 scenarios of 5 variants, split by scenario). The effective sample is nearer 40 than 200, so the cluster interval is the one to read. Source: `release/hf/qwen/results.json` and `release/hf/bge/results.json`.

| | Model A (Qwen3.5-0.8B-Base, last-token head) | Model B (bge-small, logistic head) |
|---|---|---|
| Test, right of 200 | 181 (0.905) | 194 (0.970) |
| Wilson 95% | 0.856 to 0.938 | 0.936 to 0.986 |
| Cluster 95% (40 scenarios) | 0.860 to 0.945 | 0.935 to 0.995 |
| Grouped 5-fold CV, right of 1,200 | 1,080 (0.900), cluster 0.881 to 0.919 | 1,129 (0.941), cluster 0.920 to 0.959 |
| Weakest route on the test split | `refund_claim`, recall 0.76, F1 0.792 | `refund_claim`, recall 0.88, F1 0.917 |
| Expected calibration error (10 bins), test | 0.039 before and 0.043 after temperature | 0.440 before and 0.029 after temperature |
| Median latency per message, batch 1, 4 threads | 649.1 ms, p95 707.1 (Hetzner, float32) | 35.1 ms, p95 44.4 (Hetzner); 39.0 ms, p95 50.3 (this Mac) |

Model A ranks below model B on the point estimate. The cluster intervals overlap (0.860 to 0.945 against 0.935 to 0.995), so 40 scenarios cannot separate them with confidence. The card for model A says where it ranks.

### The Qwen probe against its prediction

`release/hf/qwen/PROTOCOL.md` was committed in `25391cc` at 21:58 on 9 December, before the features were extracted in `6c0b75a` at 22:31. It predicted 182 of 200 (91.0%), range 170 to 192 (85.0% to 96.0%). The head measured **181 of 200**, 1 below the point prediction and inside the range, so the prediction held (`prediction_held: true` in `results.json`).

Four more results sit beside it, each labelled in the results files. The first has been packaged since 10 December 2026 (see "The second head of model A" below). The other three have not:

| Row | Result | Decision |
|---|---|---|
| Mean-pooled features, same head procedure | 192 of 200 (0.960, cluster 0.930 to 0.985); post hoc CV 1,125 of 1,200 against the primary head's 1,080, ahead in all five folds | Model A keeps the last-token head as its one-call model. On 10 December 2026 Ben decided to ship the mean-pooled head as a second file in the same repository, labelled post hoc |
| int8 dynamic quantisation of model A (task 1.8) | The unchanged head on int8 features: 165 of 200 (0.825); 2.2 times faster (0.305 s against 0.660 s per message in one process) | No variant passed the floor pre-registered in `470b848`, so none is published |
| Small decoders, same frozen last-token procedure (task 1.10) | Qwen3-0.6B-Base 188 (cluster 0.900 to 0.975), granite-4.0-350m 185 (0.890 to 0.955), SmolLM2-360M 173 (0.800 to 0.920); LFM2.5-350M-Base skipped, its tokenizer class did not load | Intervals overlap model A's, so the data show no difference. Ben decided on 10 December 2026: comparison rows only, not published |
| Qwen3-Embedding-0.6B plus a logistic head (task 1.9) | 187 of 200 (0.935, cluster 0.885 to 0.975) against bge-small's 194 | Decided before the run that it is not published |

## Round trip from the private repositories (task 3.3)

These are the results of task 3.3, taken before the mean-pooled head went up, so model A has 11 files here. The repeat for the 13-file repository is in the section after this one.

Each model was loaded from a fresh folder with the call a user makes, no token, offline, and the 200 test messages were run one at a time. Records: `release/hf/roundtrip_model-bge_{fetch,predict}.json` and `release/hf/roundtrip_model-qwen_{fetch,predict}.json`, each with its `.log`.

| | Model A | Model B |
|---|---|---|
| Downloaded on | this Mac, 61.4 s, then copied to Hetzner with rsync | this Mac, 5.6 s |
| Files matching the list (size and SHA-256) | 11 of 11, again on Hetzner | 16 of 16 |
| Loaded on | Hetzner, transformers 5.27.0, torch 2.15.0+cpu | this Mac, transformers 4.57.6, sentence-transformers 3.4.1 |
| Load call | `AutoModelForSequenceClassification.from_pretrained(<dir>)`, 4.6 s, no missing, unexpected or mismatched key | `SentenceTransformer(<dir>)`, 0.2 s, modules Transformer, Pooling, Normalize, Dense |
| 200 messages, one at a time | 132.8 s (0.664 s each) | 7.4 s (0.037 s each) |
| Labels that differ from the fitting script | 0 | 0 |
| Largest logit difference (limit 1e-3) | 5.53e-06 | 1.31e-06 |
| Right of 200 | 181 | 194 |

Model A took the `copy` route: the table "Waiting for Ben" in the plan leaves the choice between sending a token to Hetzner and copying, and copying sends no credential. A download made on Hetzner with a token of its own was therefore not tested.

## The second head of model A: mean-pooled features (post hoc)

We want a buyer to run the 192 of 200 result and see it for themselves. Two files in the model A repository make that possible: `head_mean_pooled.safetensors` (139,904 bytes, SHA-256 `3c78ea8a3bd68e5ff689f7beec9a0c72dfb2a566f12fd12e2cd8d7c2bdf391ba`) and `mean_pooled_example.py` (907 bytes, SHA-256 `2d1db7793e55cad08fb4dc308f78db06c8f52cd72c4c58b592dcb7f7eaddaf1c`, 15 lines). The example loads the repository with `AutoModel` and `AutoTokenizer`, averages the final-norm hidden state over the attention mask, multiplies by the head and prints the route. Both heads read the same weights. Source of the figures: `release/hf/qwen/results.json` (`head`, `test`, `cv` for the last-token head; `comparison_rows.mean_pooled` and `mean_pooled_head` for the mean-pooled head).

The protocol fixed the last-token head as primary before any test message was scored. The mean-pooled head was chosen after that count was known, so every place that shows its number says post hoc. The card for model A says so, and so does the `mean_pooled_head` block of `results.json`.

| | Last-token head (primary) | Mean-pooled head (post hoc) |
|---|---|---|
| Training, right of 800 | 800 (1.000) | 800 (1.000) |
| Calibration, right of 200 | 176 (0.880) | 181 (0.905) |
| C chosen on calibration | 1.0 | 0.1 |
| Test, right of 200 | 181 (0.905) | 192 (0.960) |
| Test Wilson 95% | 0.856 to 0.938 | 0.923 to 0.980 |
| Test cluster 95% (40 scenarios) | 0.860 to 0.945 | 0.930 to 0.985 |
| Test macro precision, recall, F1 | 0.905, 0.905, 0.904 | 0.961, 0.960, 0.960 |
| Weakest route on the test split | `refund_claim`, recall 0.76, F1 0.792 | `refund_claim`, recall 0.84, F1 0.894 |
| Grouped 5-fold CV, right of 1,200 | 1,080 (0.900), cluster 0.881 to 0.919 | 1,125 (0.938), cluster 0.917 to 0.955 |
| CV Wilson 95% | 0.882 to 0.916 | 0.922 to 0.950 |
| CV macro F1 | 0.900 | 0.937 |
| Right per fold of 240 (folds 1 to 5) | 207, 217, 220, 221, 215 | 224, 222, 225, 229, 225 |

Both heads fit the 800 training messages perfectly (1,024 features, 800 rows), so only the held-out rows say anything about quality. The mean-pooled head is 11 messages ahead on the test split and 45 ahead in cross-validation, and ahead in all five folds. The cluster intervals of the two heads overlap on both measures (0.860 to 0.945 against 0.930 to 0.985 on the test split; 0.881 to 0.919 against 0.917 to 0.955 in cross-validation), so 40 scenarios cannot separate them with confidence. The Wilson intervals of the cross-validation treat the 1,200 messages as independent and do not overlap, and the cluster reading is the one the cards give.

### Round trip after the upload of the mean-pooled head (task 2.2 of `docs/hf_meanpool_plan.md`)

Records: `release/hf/roundtrip_model-qwen_mean_pooled.json` (the combined record) with its parts `..._fetch`, `..._predict` and `..._check` (each `.json` and `.log`), `release/hf/publish_upload_meanpool.json` and `.log` (the upload; `..._rerun` is the same upload a second time, which made no commit), and `..._disk.log`.

| | Last-token head | Mean-pooled head |
|---|---|---|
| Downloaded | this Mac, 68.2 s, head `38f452e25cc0`, then copied to Hetzner with rsync (271 s) | the same folder |
| Files matching the list (size and SHA-256) | 13 of 13, again on Hetzner | the same 13 |
| Run on Hetzner | `AutoModelForSequenceClassification.from_pretrained(<dir>)`, no token, 130.3 s (0.651 s each) | `mean_pooled_example.py` in one child process, offline, fp32, 140.9 s (0.655 s each), peak 2,548.5 MB |
| Right of 200 | 181 | 192 |
| Labels that differ from the stored predictions | 0 | 0 (also 0 from the head file and `qwen_features.npz` alone) |
| Largest logit difference (limit 1e-3) | 5.53e-06 | not applicable: the script prints a route |

An anonymous request to the repository API, to `README.md` and to `head_mean_pooled.safetensors` answered 401 each. Hetzner free space was 7,569,984 KB before and 7,569,900 KB after the scratch copy was removed.

## What was left alone, and what waits for Ben

- **All three repositories stay private.** Flipping one is Ben's `go`.
- **A public Space `chelseaai/README` already exists.** The Hub shows it created at 21:07 UTC on 9 December by `benji1a` (commits "initial commit", "first draft", "tweak"; 1,610-byte `README.md`, static, public, answers 200). No script in this repository creates a Space, so I do not know who made it, and I did not change it. Its text differs from the bundled card `release/hf/cards/space.md` (1,544 bytes, hash `7b6621f2afea`): it lists one model, `chelseaai/meridian-router`, and no repository of that name exists (the org holds two models, one dataset and this Space), and its dataset link points at a private repository. Both links answer 401 to an anonymous visitor. It also carries the phrase "our sister brand" and a workshop link to `/en/training`. Task 2.6 found that page does not list the workshop. When Ben says `go`, the step is to update this Space with the bundled card, not to create it.
- **Not touched:** the Kev adapter, the LFM2.5 and ModernBERT heads (comparison rows only), the Qwen3-0.6B-Base variant, `chelseaai.co.uk`.
- **Disk, read on 10 December 2026.** Hetzner root: 7,700,976 KB free (80% used) after task 3.3, 7,569,900 KB free after task 2.2 of the mean-pooled plan, and 2,973,980 KB free (93% used, 31% of inodes) at 10:42 UTC. The drop of 4.6 GB is not from this release: `/root/hf-release-scratch` holds 11 MB of scripts and logs. The large new items were not created by this release: `/root/miniforge3` (3.3 GB, with an environment named `ux-research` and the installer `/root/mf.sh`), `/root/ux-research` (1.7 GB) and a `python` process (PID 2650817, 2 minutes old, 2.9 GB resident). Nothing was deleted or stopped. Memory available on Hetzner was 3,051 MB with the screen `whismi-chain6` live, so a test suite there waits for it. This Mac: 38 GiB free; `.hf-upload/` (3.3 GB, git-ignored) stays because it holds the 13-file list for model A.
- **Go public is the one open decision.** Ben answered the others on 10 December 2026 (`docs/hf_release_plan.md`, "Decisions by Ben"): model A ships the mean-pooled head as a second file, the smaller decoders stay comparison rows, the Space text is replaced with the bundled card together with go public, and the Sovrana line, the licences, the workshop link, the reciprocal link and the Hetzner token have their answers there.

## Commits

`git log -- release/hf` lists them, oldest first. The main ones per task; the rows labelled "Mean-pooled" are tasks of `docs/hf_meanpool_plan.md`, and the commits of its task 3.1 (the Hub read and this update) come after `d9fc790` in that log:

| Task | What | Commits |
|---|---|---|
| 1.1 | Sources copied with a verified manifest | `8b575c4` |
| 1.2 | bge-small head trained and saved | `be6a2d8` |
| 1.3 | Grouped 5-fold cross-validation | `e057579`, `44b6062`, `36f1685`, `ef62fe5` |
| 1.4 | Sourced baselines table | `ef4d2e5` |
| 1.5 | Qwen probe protocol with the prediction, guard tests | `25391cc`, `a709c64`, `163359d` |
| 1.6 | Qwen features extracted on Hetzner | `6c0b75a` |
| 1.7 | Qwen head fitted and scored | `3ca3952`, `d3685cc`, `f726a0c`, `09151aa`, `c10e671`, `ea5ccf4`, `32ad1de` |
| 1.8 | int8 probe, rule pre-registered first | `470b848`, `5c77c3e`, `efab4ea`, `f11b20c`, `771163e`, `0bda549` |
| 1.9 | Qwen3-Embedding-0.6B row | `35d737d`, `5b47cf5`, `1f5a762` |
| 1.10 | Small decoder rows, rule pre-registered first | `67b936c`, `5c6d266`, `98d7793`, `9c00781` |
| 2.1 | Model A packaged as one model | `697c655` |
| 2.2 | Model B packaged as one model | `d8e6952`, `fab52af`, `f55a128` |
| 2.3 | Bundle builder | `d17a432`, `ce74c8b`, `904a5c2` |
| 2.4 to 2.6 | Cards, card guard tests, link checker | `cbd1592`, `c4a021a`, `f8974e5`, `cef4ede`, `23bfc51`, `ad6e1e9` |
| 2.7 | Latency on the packaged models | `0b918fd`, `4e5de4e`, `0fd654f` |
| 3.1 | Preflight, write access to `chelseaai` | `4d9f09e`, `9aac2ed`, `207b82e` |
| 3.2 | Private upload and its verification | `059737d`, `fad3424`, `79099ec`, `55ebed6`, `bb51b46` |
| 3.3 | Round trip from the Hub | `eaee085`, `1913b53`, `7dbe50f`, `6256f6d`, `aab1965`, `7b1b97b`, `35a19b4` |
| Mean-pooled 1.1 | Head fitted and saved, example loader | `239b241`, `0c095ff`, `5738961`, `99bc8d7`, `7d3d335`, `8c7bf1b`, `d32f2b2`, `32c852b` |
| Mean-pooled 1.2 | Loader run on the real model | `c80481d`, `38d4454`, `4b9053f`, `d52d7d7`, `6227e36`, `a4ccaae`, `e148b16`, `1ca7522`, `1465168`, `64d8024`, `f4aa89b` |
| Mean-pooled 2.1 | Card section and bundle | `9afe060`, `f6396c4`, `8630553`, `f51a3c6`, `cc8d58b`, `3525413` |
| Mean-pooled 2.2 | Upload and round trip | `a9e93e5`, `7284eb8`, `22a1815`, `f4b70fa`, `0992479`, `311b578`, `0b9c362`, `8f8cac6`, `b64da7f`, `6809149`, `5f21f3d`, `d9fc790` |

## Checks run for this record

- Every `test_hf_*.py` file, one run of 333.8 s on 10 December 2026 that began before `test_hf_release_summary.py` existed: 1,011 passed, 2 skipped (the same 2 skips as before task 3.3), exit 0.
- `test_hf_release_summary.py` (14 tests): checks this file, the workplan line and the manifest table against `release/hf/publish_upload.json`, `release/hf/qwen/results.json` and the four round-trip records, and checks that every commit cited above resolves.
- `release/hf/verify_sources.py`: `ok: 23 files match`, with the Hub table in the manifest.
