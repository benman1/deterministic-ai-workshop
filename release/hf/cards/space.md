---
title: Chelsea AI Ventures
emoji: 🧭
colorFrom: green
colorTo: blue
sdk: static
pinned: false
---

# Chelsea AI Ventures

We are an AI consultancy for UK and European companies. We build bespoke models and architectures, including agentic and machine learning systems, and we publish the small models and data behind our workshops here so you can check the numbers yourself.

**Use cases we work on:** fraud and anomaly detection, risk scoring, decision engines, product recommendation, time series forecasting, talent assessment, and private or air-gapped LLM deployments.

## What is here

- [meridian-router-qwen3.5-0.8b](https://huggingface.co/chelseaai/meridian-router-qwen3.5-0.8b): Qwen3.5-0.8B-Base with a classification head that routes customer messages to one of {{ qwen_pkg/config/num_labels }} queues. {{ qwen/test/k }} of {{ qwen/test/n }} test messages right, with a median of {{ qwen/latency_ms/hetzner/median | dec1 }} ms per message on {{ qwen/latency_ms/hetzner/threads }} CPU threads.
- [meridian-router-bge-small](https://huggingface.co/chelseaai/meridian-router-bge-small): BAAI/bge-small-en-v1.5 with a logistic-regression head that routes customer messages to one of {{ bge_pkg/config/output_dimension }} queues. {{ bge/test/k }} of {{ bge/test/n }} test messages right, with a median of {{ bge/latency_ms/hetzner/median | dec1 }} ms per message on {{ bge/latency_ms/hetzner/threads }} CPU threads.
- [meridian-triage](https://huggingface.co/datasets/chelseaai/meridian-triage): the synthetic messages both models were trained and tested on, split by scenario. The labels have not been checked by a person.

## Where to find us

- [chelseaai.co.uk](https://www.chelseaai.co.uk/?utm_source=huggingface&utm_medium=org-card&utm_campaign=org-profile): services, case studies, training.
- [Sovrana](https://www.sovrana.ai/?utm_source=huggingface&utm_medium=org-card&utm_campaign=org-profile): for the Kingdom of Saudi Arabia.
