# Probe 35: Kev-0.8B as a router on the Meridian test messages (protocol, written 7 December 2026 before scoring)

**Question.** Can Kev-0.8B (a Qwen3.5-0.8B decoder with a LoRA adapter and a pointer head, https://huggingface.co/jaredpalmer/kev-0.8b, Apache-2.0) route the 200 Meridian test messages as well as the bge-small encoder with a logistic-regression head (194 of 200, 97.0%, notebook 01)?

**Setup.** Kev repo commit 0588f85, CPU only (Hetzner, 4 cores), served with `python -m kev.serve --device cpu` and `KEV_DTYPE=bf16` because another process left 2.6 GB of memory free (the README says bf16 probabilities differ from fp32 by up to about 0.03). One `choice` question with the eight routes as options, called through `/v1/systemone`. No training, no fine-tuning, no change to the released weights. The temperature stored in the checkpoint (2.35) is applied by the server.

**Arms (fixed now).**
- A (primary): each option carries the one-line description in `routes.json`, written before any scoring and not edited afterward.
- B: option names only (descriptions null).

**Data.** The 200 messages with `split == "test"` in `data/meridian_triage.jsonl`. Nothing from the train or calibration split is used.

**Measures.** Accuracy with a Wilson 95% interval; accuracy bootstrap interval clustered by scenario (5 variants share a scenario); exact McNemar test against the encoder's per-message predictions; median and 95th-percentile latency per request on this CPU; the confidence of wrong answers.

**Kill criteria.** (a) Arm A accuracy below 90% with the upper end of its Wilson interval below the encoder's 97.0%: Kev-0.8B is not a competitor on this task. (b) More than 5% of requests fail or return an option outside the eight routes. (c) Median latency above 2 seconds on this CPU: not usable as a CPU router.

**Not tested here.** Kev-4B and larger (weights too large for this box), fp32 weights, fine-tuning, other languages.

## Outcome (appended 7 December 2026 after scoring)

Arm A 155/200 (77.5%, Wilson 71.2 to 82.7), arm B 115/200 (57.5%, 50.6 to 64.1), encoder 194/200. Criteria (a) and (c) fire in both arms, (b) does not. Details: `README.md`, `analysis.out`.
