# Probe: frozen Qwen3.5-0.8B-Base with a last-token logistic head on the Meridian messages (protocol, written 9 December 2026 before any Qwen feature was extracted)

**Question.** Does the frozen `Qwen/Qwen3.5-0.8B-Base`, read at the last token and fed to a logistic head, route the 200 Meridian test messages, and what does it cost on the 4-core Hetzner CPU? Model A of the Hugging Face release (`docs/hf_release_plan.md`) has no number yet, and its card needs one. For comparison, bge-small with a head scores 194 of 200, and Kev-0.8B (the same backbone with LoRA and a pointer head, tuned on the 800 training messages) scores 185 of 200.

**Prediction (fixed before the run).**
Prediction: 182 of 200 right (91.0%), range 170 to 192 of 200 (85.0% to 96.0%).
The count is the number of the 200 test messages that the primary head (last-token features, design item 4) routes correctly. `results.json` records `prediction_held: true` when that count lies inside the range, ends included (inclusive), and `prediction_held: false` otherwise, together with one sentence that says by how much. The basis for the range: the fine-tuned Kev-0.8B, ModernBERT-base and LFM2.5-Encoder-230M all scored 185, bge-small scored 194, and the last-token state of a decoder summarises a message less directly than the pooled embedding of an encoder trained for sentence similarity. The top of the range (192) lies under bge-small's 194, so the prediction includes that model A trails model B. A count of 193 or more makes the prediction false in the other direction.

**Facts read before writing this protocol** (9 December 2026, transformers 5.27.0 in `/root/p38-scratch/.venv` on Hetzner, model files at Hub revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`).
- `Qwen3_5ForSequenceClassification` inherits `GenericForSequenceClassification`. Its `forward` runs the backbone, applies `score` to the final-norm hidden state at every position and returns the logits at the position of the rightmost token whose id differs from `pad_token_id`.
- `score` is `nn.Linear(hidden_size, num_labels, bias=False)`. It has no bias. A head with an intercept, or one fitted on centred features, cannot be stored in this class.
- `pad_token_id` is `None` in the text config of this checkpoint (the tokenizer's pad token is `<|endoftext|>`, id 248044). With `None` the class accepts only a batch of one and takes the last position (index -1).
- The tokenizer adds no BOS and no EOS token (`add_bos_token: false`), so the last token of a message is the last token of its text.
- `hidden_size` is 1024. The 1,200 messages tokenise to 14 to 66 tokens each (median 39, 43,787 in total), far below the 256 limit.
- Licence on the Hub: Apache-2.0.
- Probe 36's README says bf16 matrix multiplication on this CPU is slow but gives no timing, and probe 35 ran bf16 because another process left 2.6 GB free. The speed of bf16 against fp32 on this CPU is therefore untimed. Task 1.6 times both before choosing.

**Design.**
1. Data: the 1,200 messages in `release/hf/sources/meridian_triage.jsonl`, checked against `MANIFEST.md` before every run. Split by scenario into 800 train, 200 calibration, 200 test, exactly as in tasks 1.2 and 1.3 (40 test scenarios of 5 variants). The model reads the raw message text. There is no instruction, no template and no added token.
2. Model and numeric type: `Qwen3_5ForSequenceClassification.from_pretrained("Qwen/Qwen3.5-0.8B-Base", revision="dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68", num_labels=8, dtype=torch.float32)`. The bf16 checkpoint is upcast to float32. bf16 is used only if float32 does not fit in RAM (available memory under 5 GB at launch, or peak resident memory above 5.2 GB), and then the deviation is written under "Outcome" below.
3. Features: one forward pass per message, batch of 1, no padding, truncation at 256 tokens (none expected). Two vectors per message from the same pass, both float32 with 1,024 values: `last`, the final-norm hidden state at the last token (the input that `score` receives at the position the class picks), and `mean`, the mean of the final-norm hidden state over all positions (comparison only). Saved as `release/hf/sources/qwen_features.npz` with the arrays `ids`, `last` and `mean`. Check on 10 messages with a seeded random `score` (`torch.manual_seed(0)`): the class's own logits equal `score` applied to the saved `last` vector, maximum absolute difference under 1e-5.
4. Primary head, the one that is scored, packaged and compared with the prediction. Divide each of the 1,024 features by its standard deviation over the 800 training rows, without subtracting a mean. Fit `LogisticRegression(fit_intercept=False, max_iter=5000)` on the 800 training rows. The reason is the missing bias: `W / sigma` is exactly a `score.weight`, while centring or an intercept would need a bias that the class does not have. The grid for C is 0.001, 0.01, 0.1, 1, 10. The C with the most calibration messages right wins, and the smaller C wins a tie. If the winner is the smallest or largest value in the grid, the grid grows by one decade in that direction and the fit repeats, up to twice. Only calibration messages choose C.
5. Temperature: one scalar fitted on the 200 calibration messages by minimising their log loss, as in task 1.2. It is reported next to the head and is not folded into the weights unless task 2.1 decides so and says why.
6. Test: the 200 test messages are scored once, after C and the temperature are fixed.
7. Cross-validation: grouped 5-fold over all 1,200 messages, with the same folds as task 1.3 (`StratifiedGroupKFold(5, shuffle=True, random_state=0)` over scenarios). The scale, C and head are fitted inside each fold on that fold's training part.
8. Intervals: Wilson 95% for the count, and the cluster bootstrap over the 40 test scenarios (seed 0, 5,000 resamples) through `meridian.wilson` and `meridian.cluster_bootstrap_ci`, as in task 1.2. Also macro precision, recall and F1, the weakest route, the confusion matrix, and ECE and NLL before and after the temperature.
9. Comparison rows, reported and never packaged: (a) the `mean` features with the same head and the same C grid; (b) the `last` features with a centred scale and a fitted intercept, the usual scikit-learn recipe, which shows what the missing bias costs. Neither row can change which model is packaged or which number heads the card.

**Stop rules.**
- Before extraction, time 10 messages in float32 and in bf16 and write the full-run estimate (seconds per message times 1,200) to the log. Stop by PID if the first 50 messages take more than twice the estimate for 50 messages.
- Stop and write `release/hf/qwen/BLOCKED.md` (numbers and what would free space, no deletes) if free disk on `/` on Hetzner is under 4 GB (7.4 GB free on 9 December 2026, 80% used), or if `Qwen3_5ForSequenceClassification` imports nowhere.
- Stop by PID if any swap use appears, if resident memory passes 5.2 GB, if any feature is NaN or infinite, if any message needs more than 256 tokens, or if the `score` check in design item 3 differs by 1e-5 or more.
- One flushed log line per 50 messages with the count, the running time and the feature norm. The first lines are read as they appear.

**Reported either way.** Model A is published with the number this protocol produces, even when it trails model B. `results.json` carries the count with Wilson and cluster intervals, macro precision, recall and F1, the weakest route, the confusion matrix, the temperature with ECE and NLL before and after, the cross-validation figures, the two comparison rows, the timings and `prediction_held`. No second recipe is tried after the test count is seen: no other C grid, pooling, prompt, layer or head. Anything run after that is a post hoc addendum and is labelled so. A change to this text after the first feature is extracted goes under "Outcome" with its date and the reason, and the text above stays as it was.

**Not tested.** Prompted features (an instruction before the message), intermediate layers, bf16 features unless float32 fails to fit, LoRA or any weight change in the backbone, other Qwen3.5 sizes, other languages. The head is deterministic given the features, so the only random part is the cluster bootstrap (seed 0).

**Sources read.**
- `docs/hf_release_plan.md` (tasks 1.5 to 1.7 and 2.1)
- `release/hf/sources/meridian_triage.jsonl` and `release/hf/sources/MANIFEST.md`
- `release/hf/sources/probe36_README.md` and `release/hf/sources/probe36_analysis.out` (Kev and encoder counts, bf16 remark)
- `data/results/35_kev_meridian/PROTOCOL.md` (why probe 35 ran bf16)
- `data/results/36_kev_finetune_meridian/PROTOCOL.md` (layout of this protocol)
- `release/hf/train_router.py` and `release/hf/cv_router.py` (procedure repeated here)
- `release/hf/bge/results.json` (model B's counts)
- transformers 5.27.0 source (`Qwen3_5ForSequenceClassification`, `GenericForSequenceClassification`) and the Hub's `config.json` and `tokenizer_config.json` for the pinned revision, read on Hetzner

## Outcome

Appended below after tasks 1.6 and 1.7, dated. The text above is not edited after the first feature is extracted.

### 9 December 2026: task 1.6, features extracted

The extraction ran on hetzner-server in float32 and followed the design above. The features are in `release/hf/sources/qwen_features.npz` (9,874,340 bytes, SHA-256 `803430c921bf9f9c59ab659e9d5ccace184bc054e7a9ad0dd3702fa789f69775`, listed in `MANIFEST.md`). The log is `release/hf/qwen/extract.log`. No head has been fitted and no test message has been scored.

**Timings** (10 messages, batch of 1, 4 threads). float32 took 0.661, 0.683 and 0.689 seconds per message in three probes. bfloat16 took 1.118. bfloat16 is 1.6 times slower on this CPU, which settles the remark in probe 36's README that had no timing. The estimate was 0.689 seconds per message, 827 s for 1,200 messages. The first 50 messages took 33.4 s against an estimate of 34.4 s (the stop limit was 68.9 s). The full run took 772.0 s (0.643 seconds per message) with one flushed line per 50 messages.

**Checks that passed.**
- `Qwen3_5ForSequenceClassification` loaded the checkpoint, which is a multimodal `Qwen3_5ForConditionalGeneration` file. The only key reported missing is `score.weight`, the new head.
- All 320 `model.language_model.*` tensors of the loaded model equal the checkpoint file (vectors whole, the first 256 rows of each matrix, maximum difference 0). This guards against a name mismatch that would leave the backbone at random values while every shape check still passes.
- The class's own logits equal `score` applied to the saved `last` vector for 10 messages with a seeded random `score`, maximum absolute difference 2.86e-06 (limit 1e-05).
- No feature is NaN or infinite, no message needed more than 256 tokens, swap was never used, and available memory stayed above 1.9 GB.
- `last` has norms from 115.7 to 135.0 (mean 123.8). All 1,200 `last` vectors are distinct and none of the 1,024 columns is constant.

**Deviation from the stop rule on resident memory.** The text above stops the run when resident memory passes 5.2 GB. The probe read 5.4 GB right after loading and 5.57 GB at its peak. Of the 5.4 GB, 3.70 GB is anonymous memory and 1.73 GB is the memory-mapped checkpoint file, which the kernel drops when memory is short. The guard in `extract_features.py` therefore applies the 5.2 GB limit to anonymous memory (3,749 MB at the peak of the full run) and adds a floor of 400 MB for available memory. Read literally, "peak resident memory above 5.2 GB" would have allowed bfloat16. float32 was kept because it fits in RAM, which is the reason the protocol gives for the fallback. It also runs 1.6 times faster than bfloat16 and is the dtype that task 2.1 packages. The decision was made after the probe and before any feature was saved. A test (`test_a_large_file_backed_resident_size_does_not_stop_the_run`) pins the rule.

**Facts for task 2.1.** The class keeps the 100,592,896-parameter vision tower of the checkpoint beside the 752,393,024-parameter language model, so it holds 852,994,112 parameters including the new `score` layer. A float32 `save_pretrained` is therefore about 3.41 GB (bfloat16 about 1.71 GB), against the 1.75 GB the plan assumed. The 20,452,864 `mtp.*` parameters are not loaded. The `causal_conv1d` and `flash-linear-attention` kernels are absent, so transformers falls back to its reference PyTorch code for the linear-attention layers. The fallback computes the same function more slowly, and the timings above include it.

### 9 December 2026: task 1.7, head fitted and scored

`release/hf/qwen/fit_head.py` ran design items 4 to 9 on `release/hf/sources/qwen_features.npz` (SHA-256 prefix `803430c921bf`, checked against `MANIFEST.md` first). It took 32 s on this Mac and loads no Qwen weights. It wrote `results.json`, `head.safetensors` (`coef` 8 x 1,024, `sigma` and the temperature, all float64) and `test_predictions.json`, and `release/hf/baselines.py`, pointed at `release/hf/qwen/results.json` with `--results`, then added the `baselines` table (exit 0). No recipe other than the one above was run before the test count was read.

**Primary head, scored once on the 200 test messages: 181 of 200 right (0.905).** Wilson 95% interval 0.856 to 0.938, cluster interval 0.860 to 0.945 (seed 0, 5,000 resamples over the 40 test scenarios), macro precision 0.905, macro recall 0.905, macro F1 0.904. The weakest route is `refund_claim` (recall 0.76, F1 0.792; 3 of its errors went to `baggage_claim`). `prediction_held` is true: 181 of 200 is 1 below the point prediction of 182 and inside the range 170 to 192. Choice of C: 171, 175, 175, 176 and 174 calibration messages right for C = 0.001, 0.01, 0.1, 1 and 10, so C = 1 won and the grid did not grow. The temperature fitted on the 200 calibration messages is 1.481. The head gets all 800 training messages right and 176 of 200 calibration messages (0.880). On the test messages the temperature lowers the log loss from 0.367 to 0.333 and leaves the 10-bin ECE where it was (0.039 before, 0.043 after).

**Cross-validation on the folds of task 1.3.** Right per fold: 207, 217, 220, 221 and 215 of 240. Mean 0.900 (sd 0.023, range 0.863 to 0.921), pooled 1,080 of 1,200 with cluster interval 0.881 to 0.919, weakest route `rebooking_request` (F1 0.815). The single split scored 0.905, 0.5 points above the mean, which is under the 3-point threshold, so the card headline stays the single-split figure. Fold 3 grew its grid once (C = 100 scored 167 against 175 for C = 10, which stayed the winner). Folds 1 and 5 picked the smaller C of a tie.

**Comparison rows (design item 9), never packaged and unable to change the headline.**
- Mean-pooled features, same head and grid: 192 of 200 (0.960), Wilson 0.923 to 0.980, cluster 0.930 to 0.985, macro F1 0.960, C = 0.1.
- Last-token features, centred scale and a fitted intercept: 178 of 200 (0.890), Wilson 0.839 to 0.926, cluster 0.830 to 0.940, macro F1 0.890, C = 0.01.

**Post hoc addendum, run after the primary test count was read.** The two comparison rows were cross-validated on the same folds, with the same inner calibration sets and the same C rule. No new recipe was added. Mean-pooled: 224, 222, 225, 229 and 225 of 240 right, pooled 1,125 of 1,200 (0.9375, cluster 0.917 to 0.955). Centred with intercept: 207, 215, 221, 221 and 217, pooled 1,081 (0.901, cluster 0.881 to 0.920). The mean-pooled features beat the primary head in each of the five folds (by 17, 5, 5, 8 and 10 messages), and the pooled cluster intervals of the two overlap by 0.2 points (0.917 to 0.919). The missing bias costs nothing measurable: the primary head and the intercept head differ by 1 of 1,200 in cross-validation.

**What follows from the rules above.** The packaged model stays the last-token head. `Qwen3_5ForSequenceClassification` returns the logits at the last token only, so a mean-pooled head needs its own pooling code and breaks the plan's single `from_pretrained` call for model A. The protocol fixed that choice before the run, and the post hoc numbers give no licence to change it. Whether to publish a mean-pooled variant as well is a decision for the person who wrote the plan, made with this addendum in front of them.

**Facts for task 2.1.** `score.weight` is `coef / sigma` from `head.safetensors`, applied to the raw `last` vector, with no bias. `test_predictions.json` holds the 200 predicted routes that tasks 2.1 and 3.3 compare against, computed in float64 from the saved features. The temperature is reported and not folded into the weights.

### 9 December 2026: task 1.8 pre-registration, written before any int8 feature is extracted

**Question.** What does int8 cost model A in accuracy and in time on the 4-core Hetzner CPU, and does the cost clear the bar for publishing a quantized variant? Nothing in this section has been run. No int8 feature exists anywhere.

**Facts read first.**
- `torch.ao.quantization.quantize_dynamic` imports in `/root/p38-scratch/.venv` (torch 2.15.0+cpu). The quantized engines are `qnnpack`, `onednn`, `x86` and `fbgemm`, and the current one is `x86`. `torchao` is not installed and nothing is installed for this task.
- The CPU is a Skylake Xeon with AVX2, AVX-512F and AVX-512BW and no AVX-512 VNNI, so int8 matrix products get no vector-neural-network shortcut. The speed is therefore measured and not assumed. Notebook 06 measured the bge-small int8 build slower than fp32 at batch 1 on a Mac CPU (median 48.5 ms against 30.6 ms).
- Hetzner was idle when this was written: load average 0.00, 5.7 GB of RAM available, no swap, 7.4 GB of disk free (80% used). The weights are downloaded again (1.7 GB) and removed afterwards, as in task 1.6.
- Notebook 06's release target for an int8 build is "int8 minus fp32 accuracy, cluster-interval lower bound >= -0.03" and "int8 prediction agreement with fp32 >= 0.97" (cell 4 of `release/hf/sources/notebook06_results.txt`). The bge-small int8 build measured a lower bound of -0.045 and failed the first target.

**Method.**
1. Load the model exactly as in task 1.6 (float32, the pinned revision, batch of 1) and run the weights check and the `score` check on it.
2. Re-extract the first 10 messages in float32 in the same process. They must equal the saved features of task 1.6 to within 1e-3, which shows that the environment reproduces task 1.6 before anything is quantized. The time per message of these 10 (after one warm-up pass) is the same-process float32 speed.
3. Apply `torch.ao.quantization.quantize_dynamic` with `{torch.nn.Linear}` and `dtype=torch.qint8`, in place, to the language model (`model.model.language_model`), with torch's default dynamic qconfig. The vision tower and the `score` layer stay float32, because no feature passes through them. Every `nn.Linear` of the language model must be replaced, and the run stops if one is left.
4. Extract the same 10 messages again and time them the same way. Print the cosine between each int8 `last` vector and the saved float32 one.
5. Extract all 1,200 messages one at a time with a flushed line per 50, then save `last` and `mean` as `release/hf/sources/qwen_features_int8.npz` (same layout as task 1.6) and the run facts as `release/hf/qwen/quantize_run.json`. The log is `release/hf/qwen/quantize.log`.

**Two heads, each scored once on the 200 test messages.**
- Head unchanged: the float32-trained head of task 1.7 (`head.safetensors`: `coef` and `sigma`, C = 1) applied to the int8 `last` vectors.
- Head refit: the procedure of task 1.7 repeated on the int8 `last` vectors (scale only, no intercept, C grid 0.001 to 10 chosen on the 200 calibration messages with the same tie and growth rules, temperature on calibration), fitted on the 800 int8 training vectors.

The float32 reference is the primary head on the float32 features, 181 of 200. The difference of a variant is (int8 right minus 181) over 200. Its interval is a paired cluster bootstrap: the per-message difference of 0/1 correctness, resampled by whole scenarios over the 40 test scenarios, seed 0, 5,000 resamples (`meridian.cluster_bootstrap_ci`). Also reported: the messages only one of the two models gets right, the exact McNemar p, the share of test messages that get the same route from both, and the median and minimum cosine between int8 and float32 `last` over all 1,200 messages.

**Speed and memory.** Features per second from the 10-message comparison in one process (the paired comparison, with the same load on the machine) and from the full 1,200-message int8 run, next to task 1.6's full float32 run of 0.643 seconds per message (a different run, so labelled as such). Memory: peak resident size of the process, anonymous memory after the load, after quantizing and at the end, and the lowest available memory seen. The peak includes the float32 load, because the model is loaded before it is quantized. A saved int8 model would peak lower. This task saves none.

**Stop rule for publishing (decided now).** A quantized variant is eligible only if it meets all three conditions, compared after rounding to 9 decimals:
1. The loss is under 2.0 points: (181 minus the int8 count) over 200 times 100 is below 2.0, which allows at most 3 messages lost. A loss of exactly 2.0 points fails.
2. The lower end of the paired interval is above -4.5 points (the plan as written).
3. The lower end of the paired interval is at or above -3.0 points (notebook 06's target).

The plan called -4.5 notebook 06's bar. That figure is the lower end bge-small int8 measured, and it failed notebook 06's bar of -3.0. Condition 3 is stricter than condition 2 and decides. `results.json` records the verdict under both. Each variant is judged by itself. If both variants pass, the head unchanged ships, so that the quantized backbone reuses the one `score.weight` of the float32 model and the test counts do not choose. If only the head unchanged passes, or only the head refit passes, that one is eligible. If neither passes, no quantized variant is published, and the card quotes the numbers as a row. The agreement with float32 (0.97 in notebook 06) is reported and does not decide. What would be uploaded for an eligible variant is a later decision, because a `quantize_dynamic` model has no `save_pretrained` path in the model class. This task decides eligibility only.

**Stop rules for the run.** Those of task 1.6 apply: stop by PID if the first 50 messages take more than twice the timed estimate, if any feature is NaN or infinite, if swap is used, if anonymous memory passes 5.2 GB or available memory falls under 400 MB, or if a message needs more than 256 tokens. Two more: stop before quantizing if the float32 reference of step 2 differs from the saved features by 1e-3 or more, and stop if any `nn.Linear` of the language model is left in float32 after step 3. Disk under 4 GB free on Hetzner writes `release/hf/qwen/BLOCKED.md` with no deletes. A low cosine is a result and not a stop rule. Dynamic int8 on a decoder with a few very large activations can damage the features, and the accuracy answers the question.

**Reported either way.** The whole `quantization` block with both variants, even when accuracy collapses. No other recipe is tried after the test counts are seen: no other qconfig, no per-channel or weight-only scheme, no layer left in float32, no bfloat16. Anything run later is a post hoc addendum and is labelled so.

**Not tested.** Weight-only or per-channel int8, int4, GGUF levels of this model, keeping outlier-prone layers in float32, quantization-aware training, int8 on the Mac.

### 9 December 2026: task 1.8, int8 features extracted and scored

The run followed the pre-registration above, which was committed (`470b848`) before any int8 feature existed. Extraction ran on hetzner-server in `/root/p38-scratch/.venv` (log `release/hf/qwen/quantize.log`, run facts `quantize_run.json`). The features are `release/hf/sources/qwen_features_int8.npz` (9,874,340 bytes, SHA-256 `a0011f45a7fcf1be3bc8bb9e538d36ace4925c1d3d81f7355552df10f1a01572`, listed in `MANIFEST.md`). `release/hf/qwen/score_quantized.py` scored them and wrote the `quantization` key of `results.json`; `plot_quantization.py` drew `results_quantization.png`. No recipe other than the pre-registered one was run.

**Checks that passed.**
- The float32 reference of method step 2 equals the saved task 1.6 features exactly (largest absolute difference 0 on `last` and on `mean`, in the probe and again in the full run), so the environment reproduces task 1.6 and the difference below belongs to quantization.
- 186 of 186 `nn.Linear` layers of the language model were replaced, in 6.7 s. No int8 feature is NaN or infinite, and no stop rule fired. The first 50 messages took 14.3 s against an estimate of 14.2 s (limit 28.5 s). The full run took 339.9 s against an estimate of 342 s. Swap was never used and available memory stayed above 3.3 GB during extraction.
- The head on the float32 features reproduces `test_predictions.json` on all 200 test messages (181 right), so the head file, the saved features and the reference count agree.
- `torch.ao.quantization.quantize_dynamic` still works on torch 2.15.0+cpu. It prints a DeprecationWarning that points to `torchao` and states removal in 2.10.

**Result on the 200 test messages** (each head scored once; the difference is int8 minus float32, in percentage points, with the paired cluster interval of the pre-registration).

| Row | Right of 200 | Wilson 95% | Cluster 95% | Macro F1 | Difference | Paired cluster 95% | Only float32 right / only int8 right | Same route as float32 | Rule |
|---|---|---|---|---|---|---|---|---|---|
| float32 model, float32 head | 181 | 0.856 to 0.938 | 0.860 to 0.945 | 0.904 | none | none | none | none | reference |
| int8 model, head unchanged | 165 | 0.766 to 0.871 | 0.755 to 0.890 | 0.823 | -8.0 | -13.5 to -3.0 | 19 / 3 | 85.5% | fails |
| int8 model, head refit | 175 | 0.822 to 0.914 | 0.805 to 0.930 | 0.875 | -3.0 | -6.5 to -0.5 | 8 / 2 | 91.5% | fails |

The head refit chose C = 1 (calibration messages right 163, 168, 171, 174 and 164 for C = 0.001 to 10, so the grid did not grow), with temperature 1.247, 800 of 800 training messages and 174 of 200 calibration messages right. The weakest route is `rebooking_request` for both int8 heads (F1 0.690 and 0.692); for float32 it was `refund_claim`. The exact McNemar p is 0.001 for the head unchanged and 0.109 for the head refit, which has only 10 discordant messages.

**Decision by the rule written before the run: no quantized variant is published.** The head unchanged loses 8.0 points and its interval lower end is -13.5. The head refit loses 3.0 points, which is not under 2.0, and its lower end of -6.5 is under both floors. Both variants also fail the plan's rule as it was first written (loss under 2 points, lower end above -4.5), so correcting the floor from -4.5 to -3.0 changed no verdict. The model card quotes these numbers as a row beside the float32 result (task 2.4).

**Speed.** In one process, on the same 10 messages after one warm-up pass each, float32 took 0.660 s per message (1.52 messages per second) and int8 took 0.305 s (3.28 per second), so int8 is 2.16 times faster. The probe process measured 0.702 and 0.285 s (2.46 times). The full int8 run took 0.283 s per message (3.53 per second) against 0.643 s in task 1.6's float32 run (2.27 times; two separate runs).

**Memory.** The peak resident size of the process was 5,535 MB (5,573 MB in task 1.6), so quantizing in place leaves the peak where it was, because the model is loaded in float32 first. Anonymous memory rose from 3,724 MB after the load to 3,834 MB after quantizing, since the freed float32 weights stayed in the heap. After `malloc_trim(0)` it fell to 2,276 MB (2,361 MB at the end of the run). The int8 model itself therefore holds about 2.3 GB of anonymous memory against 3.7 GB for float32. The `malloc_trim` reading is an addition to the memory items of the pre-registration and changes no number in the result table.

**How far int8 moved the features.** The cosine between each int8 `last` vector and its float32 vector has median 0.942 and minimum 0.764 over the 1,200 messages (relative L2 error median 0.339, maximum 0.684). Notebook 06 measured median 0.974 and minimum 0.939 for bge-small int8, which lost 2.0 points.

**What this leaves open.** Per-channel or weight-only int8, and keeping the most damaged layers in float32, are listed under Not tested above and were not tried. Whether either would pass is unknown. The plan has no task for them. A saved int8 model has no `save_pretrained` path in this model class, so even a passing variant would need its own packaging decision.

### 10 December 2026: task 1.10 pre-registration, written before any small-decoder feature is extracted

**Question.** Where does the frozen Qwen3.5-0.8B-Base head sit among other small decoders under the same recipe? A reader who sees 181 of 200 will ask whether another model of 350 to 600 million parameters does better. Four rows answer it. Nothing in this section has been run, and no feature of these models exists anywhere. The rows are comparison rows. They are not packaged and they cannot change the headline of the card or which model is model A. That is decided here, so no row can select the release.

**Models** (all read on the Hub on 10 December 2026; revisions are the commits the Hub reported that day; parameters are the Hub's `safetensors.total`).

| Row key | Repo | Revision | Architecture | Parameters | Licence line read |
|---|---|---|---|---|---|
| `qwen3_0.6b_base` | `Qwen/Qwen3-0.6B-Base` | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | `Qwen3ForCausalLM` | 596,049,920 | `license: apache-2.0` (README frontmatter and the Hub tag) |
| `smollm2_360m` | `HuggingFaceTB/SmolLM2-360M` | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | `LlamaForCausalLM` | 361,821,120 | `license: apache-2.0` (README frontmatter and the Hub tag) |
| `granite_4.0_350m` | `ibm-granite/granite-4.0-350m` | `bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2` | `GraniteMoeHybridForCausalLM` | 352,379,904 | `license: apache-2.0` (README frontmatter and the Hub tag) |
| `lfm2.5_350m_base` | `LiquidAI/LFM2.5-350M-Base` | `9960764e30892e01f29a6dc23df2533fcd8bd5ae` | `Lfm2ForCausalLM` | 354,483,968 | `license: other`, `license_name: lfm1.0`, `license_link: LICENSE`; the file begins "LFM Open License v1.0" |

The plan names `ibm-granite/granite-4.0-350m`. Its README says it is "a lightweight instruct model finetuned from *Granite-4.0-350M-Base*". The other three repositories are base models. The plan's repository id is kept, so the granite row measures an instruction-tuned model, and the row says so. The base sibling `ibm-granite/granite-4.0-350m-base` exists (the Hub API answered 200) and is not run, because the plan lists the four repositories by id and adding a fifth after the fact is a new decision for Ben. The Qwen3.5 model of model A is a base model, so the granite row is the one comparison that mixes training stages.

**Facts read first.**
- This Mac's `.venv` has transformers 4.57.6, torch 2.2.2, scikit-learn 1.8.0 and numpy 1.26.4. All four model classes (`Qwen3Model`, `LlamaModel`, `GraniteMoeHybridModel`, `Lfm2Model`) import from transformers 4.57.6.
- `AutoTokenizer.from_pretrained` for `LiquidAI/LFM2.5-350M-Base` raises `ValueError: Tokenizer class TokenizersBackend does not exist or is not currently imported.` The repository's `tokenizer_config.json` names `tokenizer_class: TokenizersBackend`, a class of transformers 5. The other three tokenizers load.
- On the first test message, the three tokenizers that load add no BOS and no EOS token, so the last token of the encoding is the last token of the text (`Ġtomorrow`). The extraction checks this for all 1,200 messages and stops if the last token of any message is a special token.
- Granite's tokenizer pads on the left. The extraction uses a batch of one and no padding, so this changes nothing.
- The 1,200 messages tokenise to at most 67 tokens with the Qwen3-Embedding tokenizer, and the limit here stays 256.

**Method, the same for each model** (the script is `release/hf/decoder_comparison.py`; the log is `release/hf/qwen/decoder_comparison.log`).
1. Check the data against `MANIFEST.md` and against `release/hf/qwen/results.json` (the data hash must match). Check free disk and swap; stop if swap in use is above 90% of the total at launch.
2. Load the tokenizer and `AutoModel.from_pretrained(repo, revision=..., dtype=float32)` on the CPU. A model that does not load in transformers 4.57.6 on this Mac is skipped, and its row records the exact error. No workaround is tried: no hand-built tokenizer, no newer transformers, no other machine. Count the parameters of the loaded backbone and report them next to the Hub's figure.
3. Features: the text of the message as it is, with the tokenizer's default special tokens and no instruction, template or added token; one forward pass per message, batch of 1, no padding, truncation never applied (a message over 256 tokens stops the run); the `last_hidden_state` of the backbone, which is after the model's final normalisation, at the last position; float32. One flushed line per 100 messages with the count, the running time, the seconds per message and the mean feature norm. Saved as `release/hf/sources/decoder_features_<row key>.npz` (arrays `ids`, `last`, `revision`, `data_sha256`). The mean-pooled vector is not extracted: it was a labelled comparison for model A only.
4. Time before the full run: 10 messages (one warm-up), then the estimate for 1,200 messages is written to the log. Stop by PID if the first 50 messages take more than twice the estimate for 50.
5. The head is `fit_head.run_split` of task 1.7, unchanged: each feature divided by its standard deviation over the 800 training rows with no mean subtracted, `LogisticRegression(fit_intercept=False, max_iter=5000)`, C from {0.001, 0.01, 0.1, 1, 10} by the most calibration messages right (the smaller C on a tie, the grid grows by a decade at a winning end, up to twice), one temperature fitted on calibration, the 200 test messages scored once. Grouped 5-fold cross-validation on the folds of task 1.3 (`fit_head.cross_validate`) is part of the pre-registered row, so it is not labelled post hoc.
6. Latency: one message per call (tokenisation, forward pass and reading the last position) over the first 100 test messages after 3 warm-up calls, float32, with torch's default thread count on this Mac, median and 95th percentile. bge-small is timed in the same process straight after each model, by the same method, as the reference. Latency on this laptop moves by about a quarter with load, so the load average and the swap in use at that moment are recorded in the row, and the ratio to bge-small is the figure to quote.

**Stop rules for the run.** Stop if any feature is NaN or infinite, if any message needs more than 256 tokens, if a message's last token is a special token, if the first 50 messages take more than twice the timed estimate, or if swap in use passes 90% of the total. Report the stop and the model it hit, and do not restart with a changed recipe.

**No prediction.** None is written, as in task 1.9. The plan decides only that the rows are not published.

**Reported either way.** Every model that loads gets a row with the count, Wilson and cluster intervals, macro precision, recall and F1, the weakest route, the temperature, the cross-validation, the parameters and the latency, whatever it scores. A skipped model gets a row that says why. No second recipe is tried after the test counts are seen: no other pooling, layer, prompt, C grid or head. Anything run later is a post hoc addendum and is labelled so.

**Not tested.** Instruction-prefixed or prompted features, intermediate layers, mean pooling, bf16, int8, the base release of granite, LFM2.5 on a stack that can load its tokenizer, models above 1 billion parameters, other languages.

### 10 December 2026: task 1.10, the swap stop rule replaced before any feature was extracted

**What happened.** The first launch of `release/hf/decoder_comparison.py` passed its launch check (swap in use 88% of the total, under 90%) and stopped at message 20 of `smollm2_360m` with "swap in use is 95% of the total, over the limit of 90%". The swap file had grown from 9,216 to 10,240 MB while the model loaded and 9,693 MB were in use. Right after the stop, `sysctl -n kern.memorystatus_level` read 77 and `memory_pressure` printed "System-wide memory free percentage: 79%". The Mac had been up for three days. Nothing was saved: no feature file, no row, no head, no test message scored. The log of that attempt is `release/hf/qwen/decoder_comparison_attempt1.log`.

**Why the rule is replaced.** The share of swap in use counts pages that other processes pushed out days ago and nothing has read since. It describes the machine's history. It read 84% to 88% before this run started, so on this machine today it refuses every run, while the kernel reported most memory free. The rule was written to avoid a thrashing machine, where timings and run times become meaningless. A direct reading of current pressure serves that purpose.

**The new rule (replaces only the swap rule of the pre-registration; the text above stays as it was).** Stop if the kernel's free-memory percentage (`kern.memorystatus_level`, the figure `memory_pressure` prints) is under 25% at launch or at any check, or if swap in use grows by more than 2,048 MB over its level at the start of that model's extraction. The checks run at launch and every 10 messages. Both numbers are recorded in the log and in each row. The threshold is fixed here, before any feature exists, and was not tuned to a result. Every other rule of the pre-registration is unchanged: the features, the head, the splits, the cross-validation, the latency method and the skip rule for a model that does not load.

### 10 December 2026: task 1.10, the swap-growth rule replaced by a throughput rule before any granite or Qwen3 feature existed

**What happened.** The second launch ran with the free-memory and swap-growth rules of the amendment above. It extracted all 1,200 `smollm2_360m` messages (519.8 s, 0.433 s per message against an estimate of 0.490), saved the features and wrote the row. It then stopped `granite_4.0_350m` at message 460 with "swap in use grew by 2831 MB since the start of the extraction, over the limit of 2048 MB". The log is `release/hf/qwen/decoder_comparison_attempt2.log`. Nothing of granite was saved. On every granite line the kernel's free memory was 64% or 65%. The running average per message was 0.506, 0.457, 0.430 and 0.406 s at messages 100, 200, 300 and 400, against an estimate of 0.472 s, so the run was getting faster and was ahead of its estimate when the rule fired. A process that was being paged out would have slowed down. The swap file had grown from 10,240 to 11,264 MB. The Mac also holds other projects' Python processes, a browser and Dropbox, and the figure counts the paging of all of them, so it cannot be attributed to this run.

**The rule is replaced.** Swap in use is recorded in the log and in each row and is no longer a stop rule. The machine rules call swap a sanity check before launching and not a gate. The symptom that the swap rules stood in for is a slow run, so the replacement measures that directly: after every 100 messages, stop if those 100 messages averaged more than 3 times the timed estimate per message. The first 50 messages keep the earlier limit of twice the estimate. The free-memory floor of 25% stays, at launch and every 10 messages. The factor of 3 is fixed here, before any further feature exists, and is not tuned to a result. Every other rule of the pre-registration is unchanged.

**What this does not touch.** `smollm2_360m` was extracted under the intermediate rule, which never fired for it (swap in use went from 7,868 MB at message 100 to 7,628 MB at message 1,200, and the running average stayed between 0.42 and 0.46 s per message). The new rule would not have stopped it either, and neither rule changes a feature, a split, a head or a score. Its features and row stand.
