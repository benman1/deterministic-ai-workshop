# Probe 36: Kev-0.8B fine-tuned on the 800 Meridian training messages, on the Hetzner CPU (7 December 2026)

**Question.** Probe 35 found Kev-0.8B without Meridian training at 77.5% on the 200 test messages. Does fine-tuning on the 800 training messages the encoders saw close the gap, and what does it cost on a 4-core CPU? Protocol: `PROTOCOL.md`, written before the run.

**Run.** Kev commit 0588f85, `kev.train` in delta mode from the released `jaredpalmer/kev-0.8b`, base `Qwen/Qwen3.5-0.8B-Base` (pinned revision), LoRA rank 16, learning rate 2e-5, batch 1, accumulation 8, 1 epoch (100 optimizer steps), seed 0, bf16 frozen weights, CPU. Training: 17,367 s (4.8 hours) wall, median optimizer step 116.7 s (range 105 to 647 s while other processes ran on the box), 133,098 forward tokens, peak memory 2.12 GB, 11.3M trainable parameters, adapter 43 MB. Ten-step mean loss: 1.18, 0.44, 0.45, 0.36, 0.23, 0.21, 0.31, 0.36, 0.28, 0.12. Evaluation: the fine-tuned adapter served on CPU (bf16), `probe.py A` from probe 35 on the 200 test messages, same prompt. The adapter (45 MB, SHA-256 of the weights `1acb6194...`) is stored in the book directory under `docs/artifacts/kev-0.8b-meridian-adapter/`, not in this repository.

| Setup | Right of 200 | Accuracy (Wilson 95%) | Exact McNemar against the encoder |
|---|---|---|---|
| bge-small + logistic regression | 194 | 97.0% (93.6 to 98.6) | |
| ModernBERT-base + logistic regression (notebook 01) | 185 | 92.5% (88.0 to 95.4) | |
| LFM2.5-Encoder-230M + logistic regression (notebook 01) | 185 | 92.5% (88.0 to 95.4) | |
| Kev-0.8B fine-tuned on 800 messages (this probe) | 185 | 92.5% (88.0 to 95.4) | only encoder right 11, only Kev right 2, p = 0.0225 |
| Kev-0.8B untuned, option descriptions (probe 35) | 155 | 77.5% (71.2 to 82.7) | only encoder right 42, only Kev 3, p < 0.0001 |
| Kev-0.8B untuned, option names only (probe 35) | 115 | 57.5% (50.6 to 64.1) | only encoder right 80, only Kev 1, p < 0.0001 |

![accuracy](accuracy.png)

**Result.** One epoch on 800 messages lifts Kev-0.8B from 155 to 185 of 200 (+15 points). It then equals ModernBERT-base and LFM2.5-Encoder-230M with logistic-regression heads (185 each) and stays 9 messages behind bge-small (194). The Wilson intervals of fine-tuned Kev and bge-small overlap (88.0 to 95.4 and 93.6 to 98.6), and the paired test on the same messages favors the encoder (11 against 2, p = 0.0225). This is one run with one seed. Kev produced a valid route on all 400 requests of probes 35 and 36 combined... see `analysis.out`: 0 failed or out-of-label requests in this probe.

**Calibration after fine-tuning (`calibrate.py`, `calibration.out`).** The released temperature (2.35) was fitted to the untuned model. After fine-tuning, 13 of the 15 wrong test answers carried a top probability of 0.7 or more (8 of 45 before) and 7 of 15 carried 0.9 or more (0 of 45 before). A temperature refit on the 200 calibration messages only (best value 3.89, calibration NLL 0.326 to 0.275) gives on the test messages: NLL 0.285 to 0.228, ECE (10 bins) 0.053 to 0.038, wrong answers with top probability 0.9 or more 7 of 15 to 4 of 15, 0.7 or more 13 to 9. Accuracy is unchanged. With 15 wrong answers the counts are small and the ECE change is within noise; the NLL change is the clearer one. A confidence threshold on this model still passes 4 of its 15 test errors at 0.9, a rate that matches the book's finding that confidence triggers miss confident errors.

## Footprint (measured on the Hetzner box, 4 cores, load 1.4 to 2.6, unless noted)

| Model | Parameters | Weights on disk | Peak memory, inference | Median latency, one message | Right of 200 |
|---|---|---|---|---|---|
| bge-small + logistic regression | 33.4M | 133 MB (fp32) | 0.48 GB | 35.7 ms (p95 44.7) | 194 |
| ModernBERT-base + logistic regression | 149.0M | 599 MB | about 0.9 GB | 130.9 ms (p95 152.0) | 185 |
| LFM2.5-Encoder-230M + logistic regression | 229.7M | 919 MB (Hugging Face file size) | not measured | not measured | 185 |
| Kev-0.8B fine-tuned (bf16, CPU) | 873M base + 11.3M adapter and head | 1.75 GB base + 43 MB adapter + 2 MB head | 1.93 GB (server, after 200 messages) | 6.46 s (p95 6.85) | 185 |
| Kev-0.8B untuned (probe 35, load 3 to 4) | same | same | not measured | 6.55 s (p95 7.79) | 155 |
| Kev-4B | 4.66B base | 9.3 GB base + 0.13 GB adapter | not run (needs a GPU) | not run; README: 41.5 ms for six questions on an L40S GPU | not run |
| Kev-27B | 25.6B | 51.3 GB | not run; README: about 66 GB on a GPU | not run | not run |

Reading it: fine-tuned Kev-0.8B has 26 times the parameters of bge-small, 14 times the disk space, 4 times the inference memory and about 180 times the latency per message on the same CPU, for 9 fewer correct answers of 200. It matches ModernBERT-base's accuracy at 6 times the parameters, 2 times the memory and 50 times the latency. Training Kev-0.8B took 4.8 hours and 2.12 GB; the encoder heads in notebook 01 train in seconds. The encoder latencies are batch-1, 256-token limit, 4 threads, fp32; Kev runs bf16 (bf16 matrix multiplication on this CPU is slow, and the Kev README reports 149 ms for five questions on an Apple M5). Peak memory for the encoders is `ru_maxrss` of the process after 200 messages (ModernBERT's number comes from a process that had also loaded bge-small, so it is an upper bound near 0.9 GB).

## Not shown
- One seed, one epoch, one learning rate; a second epoch or another rate could move Kev a few points either way.
- The three encoder results use their own tuned C and a pooled embedding; Kev saw the same 800 messages and the same route descriptions in its prompt.
- Kev-4B and larger need a GPU; their rows are the repository's own claims.
- bf16 on CPU, a shared box. Latencies are properties of this setup.
- Synthetic Meridian messages (Haiku-written), English only.
