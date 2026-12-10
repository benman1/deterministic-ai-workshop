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

## Results on the Meridian triage data

| Measure | Messages | Right | Accuracy | Wilson 95% | Cluster 95% | Macro F1 |
|---|---|---|---|---|---|---|
| Test split | {{ bge/test/n }} | {{ bge/test/k }} | {{ bge/test/accuracy | pct }} | {{ bge/test/wilson | rng }} | {{ bge/test/cluster_ci | rng }} | {{ bge/test/macro_f1 | dec3 }} |
| Grouped {{ bge/cv/n_folds }}-fold cross-validation | {{ bge/cv/pooled/n }} | {{ bge/cv/pooled/k }} | {{ bge/cv/pooled/accuracy | pct }} | {{ bge/cv/pooled/wilson | rng }} | {{ bge/cv/pooled/cluster_ci | rng }} | {{ bge/cv/pooled/macro_f1 | dec3 }} |

The Wilson interval treats the messages as independent. The cluster interval resamples whole scenarios, because the variants of one scenario are not independent: {{ bge/bootstrap/n_clusters }} scenarios in the test split and {{ bge/cv/n_groups }} in the cross-validation.
