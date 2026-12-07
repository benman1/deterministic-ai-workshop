# Probe 35: Kev-0.8B as a router on the Meridian test messages (7 December 2026)

**Question.** Kev-0.8B (Qwen3.5-0.8B decoder, LoRA adapter, pointer head; https://huggingface.co/jaredpalmer/kev-0.8b, Apache-2.0; repo https://github.com/jaredpalmer/kev at commit 0588f85) routes one `choice` question over the eight Meridian routes. How does it compare with the bge-small encoder plus logistic regression head (notebook 01)? Protocol: `PROTOCOL.md`, written before scoring.

**Run.** Hetzner box, 4 CPU cores, `python -m kev.serve --device cpu` with `KEV_DTYPE=bf16`, 200 test messages, one request each through `/v1/systemone`, no training. The stored temperature (2.35) is applied by the server. bf16 is a deviation from the published fp32 evaluation (the README says probabilities differ by up to about 0.03) and was chosen because another process left 2.6 GB of memory free. Files: `armA.jsonl` (option descriptions from `routes.json`), `armB.jsonl` (option names only), `analysis.out` (from `analyze.py`), `accuracy.png`.

| Setup | Right of 200 | Accuracy (Wilson 95%) | Median latency per message | Only this setup right, against the encoder |
|---|---|---|---|---|
| bge-small + logistic regression (trained on 800 Meridian messages) | 194 | 97.0% (93.6 to 98.6) | 30.6 ms (notebook 06, Intel laptop); 35.7 ms on the same Hetzner box (probe 36) | |
| Kev-0.8B, option descriptions (arm A) | 155 | 77.5% (71.2 to 82.7) | 6.55 s (p95 7.79 s) | Kev 3, encoder 42, exact McNemar p < 0.0001 |
| Kev-0.8B, option names only (arm B) | 115 | 57.5% (50.6 to 64.1) | 4.42 s (p95 5.44 s) | Kev 1, encoder 80, exact McNemar p < 0.0001 |

![accuracy](accuracy.png)

**Result.** Kev-0.8B without fine-tuning is 19.5 points behind the trained encoder with descriptions and 39.5 points behind without them. The intervals do not overlap. Option descriptions are worth 20 points to Kev (115 against 155). Kev returned a valid route every time (0 of 400 requests failed or left the eight routes). Its top probability ranks right against wrong answers about as well in both arms (AUROC 0.79), and 8 of its 45 wrong answers in arm A carried a top probability of 0.7 or more (20 of 85 in arm B). Common confusions in arm A: rebooking requests sent to `out_of_scope` (10), visa questions to `out_of_scope` (6), refund claims to `cancellation_request` (6). In arm B: baggage claims sent to `service_complaint` (16).

**Kill criteria (PROTOCOL.md).** (a) accuracy below 90% with the Wilson upper end below the encoder's 97.0%: fires in both arms. (b) more than 5% invalid answers: does not fire. (c) median latency above 2 s on this CPU: fires in both arms.

**What this does not show.**
- Kev had no Meridian training and the encoder had 800 messages, so this compares an untuned general decision model with a task-trained encoder. It says nothing about Kev after fine-tuning on Meridian, which the Kev README reports lifts a support workload from 67.7% to 73.6% (its own measurement, not replicated here).
- The route descriptions were written once before scoring and never tuned. The `out_of_scope` description ("Not about travel bookings with the company") may pull travel messages into that route. A different wording could change arm A; arm B shows the descriptions help.
- bf16 on CPU, one machine under load. Latency is a property of this setup. The Kev README reports 149 ms for five questions on an Apple M5 for the same model and 18 to 41 ms for the 4B model on a GPU. Kev-4B and larger were not run (weights too large for this box).
- One question per request. Kev's design amortizes the shared text over several questions, so one question per message is its least favorable case for speed.
- Meridian messages are synthetic (Haiku-written), like the other probes.

**Reproduce.** On a box with Python 3.12 and torch 2.6 to 2.8: clone the repo at 0588f85, `uv pip install -e ".[serve]"`, serve with the command above, then `python probe.py A 0 armA.jsonl` and `python probe.py B 0 armB.jsonl` from this folder (`test.jsonl` is the 200 test rows), then `analyze.py` from the companion repo root with the notebook environment.


**Correction, 7 December 2026.** The first version of this table set Kev's latency on the Hetzner box beside the encoder's latency on the Intel laptop. Probe 36 measured the encoder on the Hetzner box: 35.7 ms median (p95 44.7 ms), so the fine-tuned Kev-0.8B at 6.46 s per message is about 180 times slower on the same machine. The ratio holds; the laptop figure alone was not a like-for-like comparison. Follow-up with fine-tuning and a footprint table: `../36_kev_finetune_meridian/README.md`.
