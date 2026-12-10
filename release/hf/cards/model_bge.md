---
license: mit
base_model: BAAI/bge-small-en-v1.5
datasets:
- chelseaai/meridian-triage
language:
- en
library_name: sentence-transformers
pipeline_tag: text-classification
tags:
- sentence-transformers
- text-classification
- customer-support
- routing
model-index:
- name: meridian-router-bge-small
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
      value: {{ bge/test/accuracy | dec3 }}
      name: Accuracy
    - type: f1
      value: {{ bge/test/macro_f1 | dec3 }}
      name: Macro F1
---

# meridian-router-bge-small

Sorts a customer message into one of {{ bge_pkg/config/output_dimension }} queues. It is BAAI/bge-small-en-v1.5 with a logistic-regression head, saved as one SentenceTransformer that returns {{ bge_pkg/config/output_dimension }} logits per message. The encoder weights are BAAI's and unchanged.

## Use it

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("chelseaai/meridian-router-bge-small")
queue = model.encode(["My suitcase never came off the belt in Lisbon."]).argmax(axis=1)
```

`encode` returns {{ bge_pkg/config/output_dimension }} raw logits per message, one per queue, in this order:

| Index | Queue |
|---|---|
| 0 | {{ bge/test/route_order/0 }} |
| 1 | {{ bge/test/route_order/1 }} |
| 2 | {{ bge/test/route_order/2 }} |
| 3 | {{ bge/test/route_order/3 }} |
| 4 | {{ bge/test/route_order/4 }} |
| 5 | {{ bge/test/route_order/5 }} |
| 6 | {{ bge/test/route_order/6 }} |
| 7 | {{ bge/test/route_order/7 }} |

The model stores no label names, so use the order above to turn an index into a queue. For probabilities, divide the logits by the temperature {{ bge_pkg/head/temperature | dec3 }} and apply a softmax. On the test split the expected calibration error (10 bins) is {{ bge/calibration_quality/before/ece_10 | dec3 }} for a softmax of the raw logits and {{ bge/calibration_quality/after/ece_10 | dec3 }} after the division. It was tested with sentence-transformers {{ bge_pkg/versions/sentence-transformers }} and with {{ bge/latency_ms/hetzner/versions/sentence-transformers }}.

## Results on the Meridian triage data

| Measure | Messages | Right | Accuracy | Wilson 95% | Cluster 95% | Macro F1 |
|---|---|---|---|---|---|---|
| Test split | {{ bge/test/n }} | {{ bge/test/k }} | {{ bge/test/accuracy | pct }} | {{ bge/test/wilson | rng }} | {{ bge/test/cluster_ci | rng }} | {{ bge/test/macro_f1 | dec3 }} |
| Grouped {{ bge/cv/n_folds }}-fold cross-validation | {{ bge/cv/pooled/n }} | {{ bge/cv/pooled/k }} | {{ bge/cv/pooled/accuracy | pct }} | {{ bge/cv/pooled/wilson | rng }} | {{ bge/cv/pooled/cluster_ci | rng }} | {{ bge/cv/pooled/macro_f1 | dec3 }} |

The Wilson interval treats the messages as independent. The cluster interval resamples whole scenarios, because the variants of one scenario are not independent: {{ bge/bootstrap/n_clusters }} scenarios in the test split and {{ bge/cv/n_groups }} in the cross-validation.

The packaged model and the script that fitted the head disagree on {{ bge_pkg/single/disagreements }} of {{ bge_pkg/single/n }} test messages. The weakest queue on the test split is {{ bge/test/weakest_route/route }}, with recall {{ bge/test/weakest_route/recall | pct }} and precision {{ bge/test/weakest_route/precision | pct }}.

## Other models on the same test messages

All rows use the same {{ bge/test/n }} test messages. The Qwen3 generative rows had no training; they were asked to pick from the list of queues. The rows marked unpublished are measurements only.

| Model | Setup | Right | Accuracy | Wilson 95% | Cluster 95% |
|---|---|---|---|---|---|
| meridian-router-bge-small | frozen encoder, logistic head | {{ bge/test/k }} | {{ bge/test/accuracy | pct }} | {{ bge/test/wilson | rng }} | {{ bge/test/cluster_ci | rng }} |
| meridian-router-qwen3.5-0.8b | frozen decoder, logistic head | {{ qwen/test/k }} | {{ qwen/test/accuracy | pct }} | {{ qwen/test/wilson | rng }} | {{ qwen/test/cluster_ci | rng }} |
| ModernBERT-base | frozen encoder, logistic head | {{ bge/baselines/11/k }} | {{ bge/baselines/11/accuracy | pct }} | {{ bge/baselines/11/wilson_95 | rng }} | {{ bge/baselines/11/cluster_95 | rng }} |
| LFM2.5-Encoder-230M | frozen encoder, logistic head | {{ bge/baselines/12/k }} | {{ bge/baselines/12/accuracy | pct }} | {{ bge/baselines/12/wilson_95 | rng }} | {{ bge/baselines/12/cluster_95 | rng }} |
| Qwen3-Embedding-0.6B (unpublished) | frozen embedding model, logistic head | {{ bge/comparison_rows/qwen3_embedding_0.6b/test/k }} | {{ bge/comparison_rows/qwen3_embedding_0.6b/test/accuracy | pct }} | {{ bge/comparison_rows/qwen3_embedding_0.6b/test/wilson | rng }} | {{ bge/comparison_rows/qwen3_embedding_0.6b/test/cluster_ci | rng }} |
| Kev-0.8B (unpublished) | Qwen3.5-0.8B-Base with LoRA and a pointer head, tuned on the training messages | {{ bge/baselines/22/k }} | {{ bge/baselines/22/accuracy | pct }} | {{ bge/baselines/22/wilson_95 | rng }} | {{ bge/baselines/22/cluster_95 | rng }} |
| Qwen3-1.7B, Q4_K_M | generative, no training | {{ bge/baselines/18/k }} | {{ bge/baselines/18/accuracy | pct }} | {{ bge/baselines/18/wilson_95 | rng }} | not computed |
| Qwen3-0.6B, F16 | generative, no training | {{ bge/baselines/19/k }} | {{ bge/baselines/19/accuracy | pct }} | {{ bge/baselines/19/wilson_95 | rng }} | not computed |
| One fixed queue | no model; every queue has the same number of training messages | {{ bge/baselines/24/k }} | {{ bge/baselines/24/accuracy | pct }} | {{ bge/baselines/24/wilson_95 | rng }} | not computed |

The cluster intervals of every row that trains a head overlap this model's, so the {{ bge/bootstrap/n_clusters }} test scenarios cannot rank those models. The generative Qwen3 rows score far lower: the Wilson interval of the better one ends at {{ bge/baselines/18/wilson_95/1 | pct }}, below the {{ bge/test/wilson/0 | pct }} where this model's begins.

A logistic head on the same encoder, fitted on only 8 labelled messages per queue, reaches {{ bge/baselines/10/mean_accuracy | pct }} on the test split on average over five random draws of those messages, with a range of {{ bge/baselines/10/min_accuracy | pct }} to {{ bge/baselines/10/max_accuracy | pct }}.

## Limits

- English only. Every message in the data is English.
- The messages are synthetic. Claude Haiku wrote all {{ facts/messages }} of them from route descriptions, and each label is the queue its writer was asked to illustrate. No person has read the test split.
- The test split holds {{ bge/bootstrap/n_clusters }} scenarios of {{ facts/variants_per_scenario/max }} variants each. The variants of a scenario resemble each other, so the effective sample is nearer {{ bge/bootstrap/n_clusters }} than {{ bge/test/n }}. The cluster interval accounts for this and the Wilson interval does not.
- The head knows {{ bge_pkg/config/output_dimension }} Meridian queues, one of them `out_of_scope`. A message from any other business still gets one of those labels.
- An empty message returns finite logits and the label `{{ bge_pkg/limits/empty_message/label }}`.
- Text beyond {{ bge_pkg/config/max_seq_length }} tokens is cut before encoding. The messages in the data run from {{ facts/words/min }} to {{ facts/words/max }} words.
- A word-substitution attack that swaps words for synonyms from word vectors changed the top queue of {{ bge/baselines/9/k }} of {{ bge/baselines/9/n }} attacked messages ({{ bge/baselines/9/accuracy | pct }}, Wilson {{ bge/baselines/9/wilson_95 | rng }}). The {{ bge/baselines/9/n }} were the test messages that the router answered correctly before any attack, behind a confidence cut-off.
- An int8 build of the encoder (linear layers quantized with `quantize_dynamic`) got {{ bge/baselines/6/k }} of {{ bge/baselines/6/n }} right against {{ bge/test/k }} for float32, and ran slower on a laptop CPU ({{ bge/baselines/8/values/int8_median_ms | dec1 }} ms median against {{ bge/baselines/8/values/fp32_median_ms | dec1 }} ms). No int8 build is published.
- No public benchmark of this head exists. Every number here comes from the Meridian split.

## How it was trained

The data are the {{ bge/data/split_sizes/train }} training, {{ bge/data/split_sizes/calibration }} calibration and {{ bge/data/split_sizes/test }} test messages of [chelseaai/meridian-triage](https://huggingface.co/datasets/chelseaai/meridian-triage), split by scenario so that the variants of one scenario stay together. The encoder stays frozen. Each message becomes a {{ bge/head/n_features }}-dimensional vector (`{{ bge/model/pooling }}` pooling, normalised to unit length, at most {{ bge/model/max_length }} tokens).

A scikit-learn `LogisticRegression` with up to {{ bge/head/max_iter }} iterations is fitted on those vectors. `C` is {{ bge/head/C | dec1 }}. It was picked from {{ bge/head/c_search/0/C | dec1 }}, {{ bge/head/c_search/1/C | dec1 }}, {{ bge/head/c_search/2/C | dec1 }} and {{ bge/head/c_search/3/C | dec1 }} as the value that gets the most calibration messages right (the smaller `C` wins a tie). The temperature {{ bge/head/temperature | dec3 }} minimises log loss on the calibration messages. The head gets {{ bge/head/train/k }} of {{ bge/head/train/n }} training messages and {{ bge/head/calibration/k }} of {{ bge/head/calibration/n }} calibration messages right.

The cross-validation repeats the procedure on {{ bge/cv/n_folds }} folds that keep each of the {{ bge/cv/n_groups }} scenarios in one fold (splitter seed {{ bge/cv/seed }}), and picks `C` inside each fold without looking at the held-out part. Intervals come from {{ bge/bootstrap/n_boot }} bootstrap resamples of whole scenarios (seed {{ bge/bootstrap/seed }}). Python {{ bge/versions/python }}, scikit-learn {{ bge/versions/scikit-learn }}, torch {{ bge/versions/torch }}, transformers {{ bge/versions/transformers }}.

## Latency

One message per call, {{ bge/latency_ms/hetzner/threads }} threads, {{ bge/latency_ms/hetzner/dtype }}, text in and logits out. The median and the 95th percentile come from {{ bge/latency_ms/hetzner/messages }} test messages after {{ bge/latency_ms/hetzner/warmup }} warm-up calls.

| Machine | Median | p95 |
|---|---|---|
| {{ bge/latency_ms/hetzner/machine }} | {{ bge/latency_ms/hetzner/median | dec1 }} ms | {{ bge/latency_ms/hetzner/p95 | dec1 }} ms |
| {{ bge/latency_ms/mac/machine }} | {{ bge/latency_ms/mac/median | dec1 }} ms | {{ bge/latency_ms/mac/p95 | dec1 }} ms |

The Mac run shared the machine with other applications (load average {{ bge/latency_ms/mac/load_average/start/0 | dec1 }} at the start).

## Licence

The model is released under the MIT License, as is the encoder it is built on (BAAI/bge-small-en-v1.5 at revision `{{ bge/model/revision }}`). `LICENSE` holds the MIT text copied unchanged from the FlagEmbedding repository, because the Hub repository of BAAI has no LICENSE file of its own (copyright 2022 staoxiao). `NOTICE` lists the changes against BAAI's files: the Dense head, the extra entry in `modules.json` and the files rewritten when the model was saved.

## Made by

[Chelsea AI Ventures](https://www.chelseaai.co.uk/en/case-studies/decision-engine?utm_source=huggingface&utm_medium=model-card&utm_campaign=meridian-router) builds bespoke machine learning and agentic systems for UK and European companies. The case study behind that link describes a decision engine that makes lending decisions in milliseconds. For the Kingdom of Saudi Arabia, see [Sovrana](https://www.sovrana.ai/?utm_source=huggingface&utm_medium=model-card&utm_campaign=meridian-router).
