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

## Results on the Meridian triage data

| Measure | Messages | Right | Accuracy | Wilson 95% | Cluster 95% | Macro F1 |
|---|---|---|---|---|---|---|
| Test split | {{ qwen/test/n }} | {{ qwen/test/k }} | {{ qwen/test/accuracy | pct }} | {{ qwen/test/wilson | rng }} | {{ qwen/test/cluster_ci | rng }} | {{ qwen/test/macro_f1 | dec3 }} |
| Grouped {{ qwen/cv/n_folds }}-fold cross-validation | {{ qwen/cv/pooled/n }} | {{ qwen/cv/pooled/k }} | {{ qwen/cv/pooled/accuracy | pct }} | {{ qwen/cv/pooled/wilson | rng }} | {{ qwen/cv/pooled/cluster_ci | rng }} | {{ qwen/cv/pooled/macro_f1 | dec3 }} |

The Wilson interval treats the messages as independent. The cluster interval resamples whole scenarios, because the variants of one scenario are not independent: {{ qwen/bootstrap/n_clusters }} scenarios in the test split and {{ qwen/cv/n_groups }} in the cross-validation.
