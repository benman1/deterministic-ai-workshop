---
license: cc-by-4.0
language:
- en
pretty_name: Meridian triage
task_categories:
- text-classification
language_creators:
- machine-generated
annotations_creators:
- machine-generated
source_datasets:
- original
size_categories:
- 1K<n<10K
tags:
- synthetic
- customer-support
- routing
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: calibration
    path: calibration.jsonl
  - split: test
    path: test.jsonl
---

# Meridian triage

Meridian is a fictional travel company. These are synthetic customer messages written for it, each labelled with one of {{ qwen_pkg/config/num_labels }} queues.

## Splits

| Split | Messages |
|---|---|
| train | {{ bge/data/split_sizes/train }} |
| calibration | {{ bge/data/split_sizes/calibration }} |
| test | {{ bge/data/split_sizes/test }} |

## Fields

`id`, `text`, `label`, `scenario`, `variant`, `persona`, `boundary` and `split`.
