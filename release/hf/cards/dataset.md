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

## How the messages were made

Eight Claude Haiku subagents, one per queue, wrote the messages on 17 October 2026 from the queue definitions. Each queue has {{ facts/scenarios_per_route/max }} scenarios (a situation a customer might write about) and each scenario has {{ facts/variants_per_scenario/max }} variants, one per writer style. The last five scenarios of each queue are boundary cases that mention a neighbouring queue, so the data hold {{ facts/boundary_messages }} boundary messages. The generator had no random seed, so running it again gives different text.

Checks that were run: valid JSON, {{ facts/messages_per_route/max }} messages and {{ facts/scenarios_per_route/max }} scenarios per queue, no duplicate texts, and no message that names its own queue. The labels were not checked by a person. Each label is the queue its writer was asked to illustrate, and nobody has read the test split to confirm it.

## Splits

The messages are split by scenario with seed 20261030, so the {{ facts/variants_per_scenario/max }} variants of one situation never end up in different splits.

| Split | Messages |
|---|---|
| train | {{ bge/data/split_sizes/train }} |
| calibration | {{ bge/data/split_sizes/calibration }} |
| test | {{ bge/data/split_sizes/test }} |

The calibration split exists to choose a regularisation strength and a temperature. The test split holds {{ bge/bootstrap/n_clusters }} clusters of {{ facts/variants_per_scenario/max }} variants, so the effective sample is smaller than {{ bge/data/split_sizes/test }}. Report intervals that resample whole scenarios, because a standard error that treats the messages as independent is too narrow.

## Fields

| Field | Content |
|---|---|
| `id` | a unique identifier made of the queue, the scenario and the variant |
| `text` | the customer message, {{ facts/words/min }} to {{ facts/words/max }} words |
| `label` | one of {{ qwen_pkg/config/num_labels }} queues |
| `scenario` | the situation, numbered within its queue |
| `variant` | which of the {{ facts/variants_per_scenario/max }} wordings of the scenario this is |
| `persona` | the writer style of the variant, such as rushed, polite, terse or angry |
| `boundary` | true for the boundary scenarios that mention a neighbouring queue |
| `split` | train, calibration or test |

## Limits

- English only.
- Synthetic text from one generator. Real customers write differently, and a model that does well here has not been shown to do well on their messages.
- The labels are the generator's intent and have not been verified by a person.
- The queues belong to a fictional travel company. They are not a standard taxonomy.

## Models trained on it

[meridian-router-bge-small](https://huggingface.co/chelseaai/meridian-router-bge-small) and [meridian-router-qwen3.5-0.8b](https://huggingface.co/chelseaai/meridian-router-qwen3.5-0.8b) are logistic heads fitted on the train split, with the calibration split used to choose their settings.

## Licence

The dataset is released under CC BY 4.0.

## Made by

[Chelsea AI Ventures](https://www.chelseaai.co.uk/en/case-studies/decision-engine?utm_source=huggingface&utm_medium=dataset-card&utm_campaign=meridian-router) builds bespoke machine learning and agentic systems for UK and European companies. For the Kingdom of Saudi Arabia, see [Sovrana](https://www.sovrana.ai/?utm_source=huggingface&utm_medium=dataset-card&utm_campaign=meridian-router).
