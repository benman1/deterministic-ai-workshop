---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B-Base
datasets:
- chelseaai/meridian-triage
language:
- en
library_name: transformers
pipeline_tag: text-classification
tags:
- text-classification
- customer-support
- routing
model-index:
- name: meridian-router-qwen3.5-0.8b
  results:
  - task:
      type: text-classification
      name: Text classification
    dataset:
      name: Meridian triage
      type: chelseaai/meridian-triage
      split: test
    metrics:
    - type: accuracy
      value: {{ qwen/test/accuracy | dec3 }}
      name: Accuracy
    - type: f1
      value: {{ qwen/test/macro_f1 | dec3 }}
      name: Macro F1
---

# meridian-router-qwen3.5-0.8b

Sorts a customer message into one of {{ qwen_pkg/config/num_labels }} queues. It is Qwen3.5-0.8B-Base with a trained classification head on the last token. The backbone weights are Qwen's and unchanged.

## Use it

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("chelseaai/meridian-router-qwen3.5-0.8b")
model = AutoModelForSequenceClassification.from_pretrained("chelseaai/meridian-router-qwen3.5-0.8b")
```

```python
inputs = tokenizer(["My suitcase never came off the belt in Lisbon."], return_tensors="pt")
print(model.config.id2label[model(**inputs).logits.argmax(-1).item()])
```

The model loads in {{ qwen/model/dtype }} with no extra argument and holds {{ qwen_pkg/parameters | whole }} parameters. The repository keeps Qwen's vision tower ({{ qwen_pkg/weights_vs_hub_checkpoint/model.visual./tensors }} tensors, equal to Qwen's) beside the language model and has no `mtp` head. `config.json` holds the queue names, so `model.config.id2label` turns an index into a queue. The `pad_token_id` is set, so a padded batch of messages works. It was tested with transformers {{ qwen_pkg/versions/transformers }} and torch {{ qwen_pkg/versions/torch }}.

For probabilities, divide the logits by the temperature {{ qwen_pkg/head/temperature | dec3 }} and apply a softmax. On the test split the expected calibration error (10 bins) is {{ qwen/calibration_quality/before/ece_10 | dec3 }} for a softmax of the raw logits and {{ qwen/calibration_quality/after/ece_10 | dec3 }} after the division, so the division does not lower the error for this model.

## Results on the Meridian triage data

| Measure | Messages | Right | Accuracy | Wilson 95% | Cluster 95% | Macro F1 |
|---|---|---|---|---|---|---|
| Test split | {{ qwen/test/n }} | {{ qwen/test/k }} | {{ qwen/test/accuracy | pct }} | {{ qwen/test/wilson | rng }} | {{ qwen/test/cluster_ci | rng }} | {{ qwen/test/macro_f1 | dec3 }} |
| Grouped {{ qwen/cv/n_folds }}-fold cross-validation | {{ qwen/cv/pooled/n }} | {{ qwen/cv/pooled/k }} | {{ qwen/cv/pooled/accuracy | pct }} | {{ qwen/cv/pooled/wilson | rng }} | {{ qwen/cv/pooled/cluster_ci | rng }} | {{ qwen/cv/pooled/macro_f1 | dec3 }} |

The Wilson interval treats the messages as independent. The cluster interval resamples whole scenarios, because the variants of one scenario are not independent: {{ qwen/bootstrap/n_clusters }} scenarios in the test split and {{ qwen/cv/n_groups }} in the cross-validation.

![Accuracy with 95% cluster intervals for this model, its comparison rows and the other models](results_intervals.png)

Before the run, a written prediction put the test result at {{ qwen/prediction/point }} of {{ qwen/prediction/n }} right, with a range of {{ qwen/prediction/low }} to {{ qwen/prediction/high }}. The result, {{ qwen/test/k }}, fell inside the range. The packaged model and the script that fitted the head disagree on {{ qwen_pkg/single/disagreements }} of {{ qwen_pkg/single/n }} test messages when each message is run alone, and on {{ qwen_pkg/batched/disagreements }} of {{ qwen_pkg/batched/n }} in padded batches of {{ qwen_pkg/batched/batch_size }}. The weakest queue on the test split is {{ qwen/test/weakest_route/route }}, with recall {{ qwen/test/weakest_route/recall | pct }} and precision {{ qwen/test/weakest_route/precision | pct }}.

## A second head on mean-pooled features

The repository holds a second head for the same backbone, `head_mean_pooled.safetensors`. It reads the mean of the final-norm hidden state over all tokens of a message. The `score` layer inside `model.safetensors` reads the last token only. To run the second head, download the repository and call the script `mean_pooled_example.py` that sits beside it:

```bash
hf download chelseaai/meridian-router-qwen3.5-0.8b --local-dir meridian-router
python meridian-router/mean_pooled_example.py meridian-router \
  "My suitcase never came off the belt in Lisbon."
```

The script loads the folder with `AutoModel` in {{ qwen/model/dtype }}, averages the hidden state over the attention mask, multiplies the mean by the `weight` array of the head file and prints the queue with the highest score, a `|` and the message. It takes one message per argument and prints no probability. The head has no intercept.

| Head | Test split | Wilson 95% | Cluster 95% | Cross-validation | Wilson 95% | Cluster 95% |
|---|---|---|---|---|---|---|
| Last token (`score` layer in `model.safetensors`) | {{ qwen/test/k }} of {{ qwen/test/n }} | {{ qwen/test/wilson | rng }} | {{ qwen/test/cluster_ci | rng }} | {{ qwen/cv/pooled/k }} of {{ qwen/cv/pooled/n }} | {{ qwen/cv/pooled/wilson | rng }} | {{ qwen/cv/pooled/cluster_ci | rng }} |
| Mean-pooled (`head_mean_pooled.safetensors`, post hoc) | {{ qwen/comparison_rows/mean_pooled/test/k }} of {{ qwen/comparison_rows/mean_pooled/test/n }} | {{ qwen/comparison_rows/mean_pooled/test/wilson | rng }} | {{ qwen/comparison_rows/mean_pooled/test/cluster_ci | rng }} | {{ qwen/comparison_rows/mean_pooled/cv/pooled/k }} of {{ qwen/comparison_rows/mean_pooled/cv/pooled/n }} | {{ qwen/comparison_rows/mean_pooled/cv/pooled/wilson | rng }} | {{ qwen/comparison_rows/mean_pooled/cv/pooled/cluster_ci | rng }} |

The mean-pooled head was found after the test count of the last-token head was known, so its result is post hoc. The protocol fixed the last-token head as the primary head before any test message was scored, and the result of this model stays {{ qwen/test/k }} of {{ qwen/test/n }}. The cluster intervals of the two heads overlap on the test split and in the cross-validation.

## Other models on the same test messages

All rows use the same {{ qwen/test/n }} test messages. Rows marked unpublished are measurements only. Rows marked post hoc were run after the test count of this model was known. The Qwen3 generative rows had no training; they were asked to pick from the list of queues.

| Model | Setup | Right | Accuracy | Wilson 95% | Cluster 95% |
|---|---|---|---|---|---|
| meridian-router-qwen3.5-0.8b | frozen decoder, last-token logistic head | {{ qwen/test/k }} | {{ qwen/test/accuracy | pct }} | {{ qwen/test/wilson | rng }} | {{ qwen/test/cluster_ci | rng }} |
| meridian-router-bge-small | frozen encoder, logistic head | {{ bge/test/k }} | {{ bge/test/accuracy | pct }} | {{ bge/test/wilson | rng }} | {{ bge/test/cluster_ci | rng }} |
| Qwen3-0.6B-Base (unpublished) | frozen decoder, last-token logistic head | {{ qwen/comparison_rows/qwen3_0.6b_base/test/k }} | {{ qwen/comparison_rows/qwen3_0.6b_base/test/accuracy | pct }} | {{ qwen/comparison_rows/qwen3_0.6b_base/test/wilson | rng }} | {{ qwen/comparison_rows/qwen3_0.6b_base/test/cluster_ci | rng }} |
| granite-4.0-350m, the instruction-tuned release (unpublished) | frozen decoder, last-token logistic head | {{ qwen/comparison_rows/granite_4.0_350m/test/k }} | {{ qwen/comparison_rows/granite_4.0_350m/test/accuracy | pct }} | {{ qwen/comparison_rows/granite_4.0_350m/test/wilson | rng }} | {{ qwen/comparison_rows/granite_4.0_350m/test/cluster_ci | rng }} |
| SmolLM2-360M (unpublished) | frozen decoder, last-token logistic head | {{ qwen/comparison_rows/smollm2_360m/test/k }} | {{ qwen/comparison_rows/smollm2_360m/test/accuracy | pct }} | {{ qwen/comparison_rows/smollm2_360m/test/wilson | rng }} | {{ qwen/comparison_rows/smollm2_360m/test/cluster_ci | rng }} |
| Qwen3.5-0.8B-Base, mean-pooled head (post hoc) | frozen decoder, mean over all positions | {{ qwen/comparison_rows/mean_pooled/test/k }} | {{ qwen/comparison_rows/mean_pooled/test/accuracy | pct }} | {{ qwen/comparison_rows/mean_pooled/test/wilson | rng }} | {{ qwen/comparison_rows/mean_pooled/test/cluster_ci | rng }} |
| Qwen3.5-0.8B-Base, centred features and an intercept (post hoc, unpublished) | frozen decoder, last token | {{ qwen/comparison_rows/last_centred_intercept/test/k }} | {{ qwen/comparison_rows/last_centred_intercept/test/accuracy | pct }} | {{ qwen/comparison_rows/last_centred_intercept/test/wilson | rng }} | {{ qwen/comparison_rows/last_centred_intercept/test/cluster_ci | rng }} |
| ModernBERT-base | frozen encoder, logistic head | {{ qwen/baselines/11/k }} | {{ qwen/baselines/11/accuracy | pct }} | {{ qwen/baselines/11/wilson_95 | rng }} | {{ qwen/baselines/11/cluster_95 | rng }} |
| LFM2.5-Encoder-230M | frozen encoder, logistic head | {{ qwen/baselines/12/k }} | {{ qwen/baselines/12/accuracy | pct }} | {{ qwen/baselines/12/wilson_95 | rng }} | {{ qwen/baselines/12/cluster_95 | rng }} |
| Qwen3-Embedding-0.6B (unpublished) | frozen embedding model, logistic head | {{ bge/comparison_rows/qwen3_embedding_0.6b/test/k }} | {{ bge/comparison_rows/qwen3_embedding_0.6b/test/accuracy | pct }} | {{ bge/comparison_rows/qwen3_embedding_0.6b/test/wilson | rng }} | {{ bge/comparison_rows/qwen3_embedding_0.6b/test/cluster_ci | rng }} |
| Kev-0.8B (unpublished) | Qwen3.5-0.8B-Base with LoRA and a pointer head, tuned on the training messages | {{ qwen/baselines/22/k }} | {{ qwen/baselines/22/accuracy | pct }} | {{ qwen/baselines/22/wilson_95 | rng }} | {{ qwen/baselines/22/cluster_95 | rng }} |
| Qwen3-1.7B, Q4_K_M | generative, no training | {{ qwen/baselines/18/k }} | {{ qwen/baselines/18/accuracy | pct }} | {{ qwen/baselines/18/wilson_95 | rng }} | not computed |
| Qwen3-0.6B, F16 | generative, no training | {{ qwen/baselines/19/k }} | {{ qwen/baselines/19/accuracy | pct }} | {{ qwen/baselines/19/wilson_95 | rng }} | not computed |
| One fixed queue | no model; every queue has the same number of training messages | {{ qwen/baselines/24/k }} | {{ qwen/baselines/24/accuracy | pct }} | {{ qwen/baselines/24/wilson_95 | rng }} | not computed |

This model scores below meridian-router-bge-small ({{ bge/test/k }}) and below the tuned Kev model ({{ qwen/baselines/22/k }}). Two smaller decoders score higher on the test split with the same method: Qwen3-0.6B-Base gets {{ qwen/comparison_rows/qwen3_0.6b_base/test/k }} and granite-4.0-350m gets {{ qwen/comparison_rows/granite_4.0_350m/test/k }}. Their cluster intervals overlap this model's, as do those of every other row that trains a head, so the {{ qwen/bootstrap/n_clusters }} test scenarios cannot rank these models. The generative Qwen3 rows score far lower: the Wilson interval of the better one ends at {{ qwen/baselines/18/wilson_95/1 | pct }}, below the {{ qwen/test/wilson/0 | pct }} where this model's begins.

A head on mean-pooled features, tried after the test count was known (post hoc), gets {{ qwen/comparison_rows/mean_pooled/cv/pooled/k }} of {{ qwen/comparison_rows/mean_pooled/cv/pooled/n }} right in cross-validation against {{ qwen/cv/pooled/k }} for the last-token head. It ships as the second head file of this repository. The centred head with an intercept is not published; it gets {{ qwen/comparison_rows/last_centred_intercept/cv/pooled/k }} of {{ qwen/comparison_rows/last_centred_intercept/cv/pooled/n }} (post hoc). The cross-validation of Qwen3-0.6B-Base, granite-4.0-350m and SmolLM2-360M was written down before the run, so it is not post hoc: they get {{ qwen/comparison_rows/qwen3_0.6b_base/cv/pooled/k }}, {{ qwen/comparison_rows/granite_4.0_350m/cv/pooled/k }} and {{ qwen/comparison_rows/smollm2_360m/cv/pooled/k }} of {{ qwen/cv/pooled/n }}.

LFM2.5-350M-Base was planned as one more row and skipped, because its tokenizer would not load in the transformers version available for that run ({{ qwen/comparison_rows/lfm2.5_350m_base/reason }}). It is released under the LFM Open License v1.0 (`license: other` on the Hub).

## An int8 measurement

Quantizing the {{ qwen/quantization/method/linear_replaced }} linear layers of the language model to int8 (`{{ qwen/quantization/method/function }}`) changes the features that the head reads. With the float32 head unchanged, {{ qwen/quantization/variants/head_unchanged/test/k }} of {{ qwen/quantization/variants/head_unchanged/test/n }} test messages are right (cluster interval {{ qwen/quantization/variants/head_unchanged/test/cluster_ci | rng }}). With the head refitted on int8 features, {{ qwen/quantization/variants/head_refit/test/k }} are right ({{ qwen/quantization/variants/head_refit/test/cluster_ci | rng }}). Float32 gets {{ qwen/quantization/fp32_reference/k }}. The paired differences are {{ qwen/quantization/variants/head_unchanged/difference_from_fp32/difference_points | dec1 }} and {{ qwen/quantization/variants/head_refit/difference_from_fp32/difference_points | dec1 }} points, with cluster intervals {{ qwen/quantization/variants/head_unchanged/difference_from_fp32/cluster_ci_points/0 | dec1 }} to {{ qwen/quantization/variants/head_unchanged/difference_from_fp32/cluster_ci_points/1 | dec1 }} and {{ qwen/quantization/variants/head_refit/difference_from_fp32/cluster_ci_points/0 | dec1 }} to {{ qwen/quantization/variants/head_refit/difference_from_fp32/cluster_ci_points/1 | dec1 }}.

In one process, int8 ran {{ qwen/quantization/speed/int8_speed_over_fp32_same_process | dec2 }} times faster ({{ qwen/quantization/speed/int8_features_per_second_same_process | dec2 }} against {{ qwen/quantization/speed/fp32_features_per_second_same_process | dec2 }} messages per second). The int8 model held about {{ qwen/quantization/memory/anon_after_trim_mb | whole }} MB of anonymous memory against {{ qwen/quantization/memory/anon_after_load_mb | whole }} MB for float32, and the peak of the process did not fall because the float32 model loads first. A rule written before the run asked for a loss under {{ qwen/quantization/gate/rule/max_loss_points_exclusive | dec1 }} points. Neither variant met it, so no int8 variant is published.

![Accuracy of the float32 head and the two int8 variants](results_quantization.png)

## Limits

- English only. Every message in the data is English.
- The messages are synthetic. Claude Haiku wrote all {{ facts/messages }} of them from route descriptions, and each label is the queue its writer was asked to illustrate. No person has read the test split.
- The test split holds {{ qwen/bootstrap/n_clusters }} scenarios of {{ facts/variants_per_scenario/max }} variants each. The variants of a scenario resemble each other, so the effective sample is nearer {{ qwen/bootstrap/n_clusters }} than {{ qwen/test/n }}. The cluster interval accounts for this and the Wilson interval does not.
- The head knows {{ qwen_pkg/config/num_labels }} Meridian queues, one of them `out_of_scope`. A message from any other business still gets one of those labels.
- An empty message raises an error inside the model.
- A message that ends in the literal text `<|endoftext|>` is treated as padding, so the head reads the token before it.
- Text is not cut. The messages in the data run from {{ facts/words/min }} to {{ facts/words/max }} words, so the behaviour on long text is unmeasured.
- No public benchmark of this head exists. Every number here comes from the Meridian split.

## How it was trained

The data are the {{ qwen/data/split_sizes/train }} training, {{ qwen/data/split_sizes/calibration }} calibration and {{ qwen/data/split_sizes/test }} test messages of [chelseaai/meridian-triage](https://huggingface.co/datasets/chelseaai/meridian-triage), split by scenario so that the variants of one scenario stay together. The backbone stays frozen at revision `{{ qwen/model/revision }}`. Each message becomes the final-norm hidden state at its last token, a {{ qwen/model/n_features }}-dimensional vector, with at most {{ qwen/model/max_length }} tokens in {{ qwen/model/dtype }}.

Each feature is divided by its standard deviation over the training messages and no mean is subtracted. A scikit-learn `LogisticRegression` with no intercept and up to {{ qwen/head/max_iter }} iterations is fitted on the result. `C` is {{ qwen/head/C | dec1 }}. It was picked from a grid of five values, a factor of ten apart, from {{ qwen/head/c_grid_final/0 | dec3 }} to {{ qwen/head/c_grid_final/4 | dec1 }}, as the value that gets the most calibration messages right (the smaller `C` wins a tie). The fitted weights divided by the standard deviations become the `score` layer. That layer has no bias. The temperature {{ qwen/head/temperature | dec3 }} minimises log loss on the calibration messages. The head gets {{ qwen/head/train/k }} of {{ qwen/head/train/n }} training messages and {{ qwen/head/calibration/k }} of {{ qwen/head/calibration/n }} calibration messages right.

The cross-validation repeats the procedure on {{ qwen/cv/n_folds }} folds that keep each of the {{ qwen/cv/n_groups }} scenarios in one fold (splitter seed {{ qwen/cv/seed }}), and picks `C` inside each fold without looking at the held-out part. Intervals come from {{ qwen/bootstrap/n_boot }} bootstrap resamples of whole scenarios (seed {{ qwen/bootstrap/seed }}). Python {{ qwen/versions/python }}, numpy {{ qwen/versions/numpy }}, scikit-learn {{ qwen/versions/scikit-learn }}. Extracting the features of all {{ qwen/cost/messages }} messages took {{ qwen/cost/extraction_seconds | whole }} seconds at {{ qwen/cost/threads }} threads in {{ qwen/cost/dtype }}, on the machine of the latency table below.

## Latency

One message per call, {{ qwen/latency_ms/hetzner/threads }} threads, {{ qwen/latency_ms/hetzner/dtype }}, text in and logits out. The median and the 95th percentile come from {{ qwen/latency_ms/hetzner/messages }} test messages after {{ qwen/latency_ms/hetzner/warmup }} warm-up calls on {{ qwen/latency_ms/hetzner/machine }}: a median of {{ qwen/latency_ms/hetzner/median | dec1 }} ms and a p95 of {{ qwen/latency_ms/hetzner/p95 | dec1 }} ms. meridian-router-bge-small takes {{ bge/latency_ms/hetzner/median | dec1 }} ms at the median on the same machine.

## Licence

The model is released under the Apache License, Version 2.0, as is the backbone it is built on (Qwen/Qwen3.5-0.8B-Base, copyright 2026 Alibaba Cloud). `LICENSE` holds the Apache-2.0 text of the Qwen repository. `NOTICE` lists the changes against Qwen's files: the added `score` layer, the config fields for the queue names and the files rewritten when the model was saved.

## Made by

[Chelsea AI Ventures](https://www.chelseaai.co.uk/en/case-studies/decision-engine?utm_source=huggingface&utm_medium=model-card&utm_campaign=meridian-router) builds bespoke machine learning and agentic systems for UK and European companies. The case study behind that link describes a decision engine that makes lending decisions in milliseconds. For the Kingdom of Saudi Arabia, see [Sovrana](https://www.sovrana.ai/?utm_source=huggingface&utm_medium=model-card&utm_campaign=meridian-router).
