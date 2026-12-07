# Probe 36: fine-tune Kev-0.8B on the 800 Meridian training messages, on the Hetzner CPU (protocol, written 7 December 2026 before the run)

**Question.** Probe 35 found Kev-0.8B without Meridian training at 77.5% on the 200 test messages (encoder: 97.0%). Does fine-tuning on the same 800 training messages the encoder saw close the gap, and what does that cost in time and memory on a 4-core CPU?

**Setup.** Kev repo commit 0588f85. `python -m kev.train` in delta mode (`--init_from jaredpalmer/kev-0.8b`, the README's recipe for own data), base `Qwen/Qwen3.5-0.8B-Base` pinned at revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68, LoRA rank 16 (the released adapter's), learning rate 2e-5 (the README's starting value), batch 1, accumulation 8 (100 optimizer steps for 800 records), 1 epoch, seed 0, `--weights_dtype bf16`, `--checkpointing 1`, `--device cpu`. Data: `train.jsonl`, the 800 Meridian `train` messages as one `choice` question with the same eight route descriptions as probe 35 arm A (`routes.json`). The 200 `calibration` messages are not used (the released temperature stays; accuracy does not depend on it). The test messages are not touched until training ends.

**Evaluation.** Serve the fine-tuned adapter on CPU (bf16) and run probe 35's `probe.py A` on the 200 test messages. Same prompt, same descriptions. Accuracy with Wilson 95% interval, exact McNemar against the encoder (194 of 200) and against the untuned Kev (155 of 200).

**Cost estimate before launch (from a timed 2-step run, load average about 4).** Step 2 took 118 s for 8 records (14.7 s per record), peak memory 2.12 GB. One epoch of 100 steps: about 3.3 hours. Evaluation: about 22 minutes (probe 35 arm A took 6.55 s per message).

**Kill criteria.** (a) The first 10 steps take more than 40 minutes (twice the estimate): stop, the box is too loaded. (b) The printed loss at step 30 is not below the loss at step 10: stop, the run is not learning. (c) Peak memory above 3.5 GB or a swap spike: stop.

**Not tested.** More than one epoch, other learning rates, fp32 weights, Kev-4B, fine-tuning with the calibration messages, other seeds (one run, so a gap smaller than a few points between this run and the encoder is not resolved).

## Outcome (appended 7 December 2026 after the run)

The run took 17,367 s (4.8 hours; the estimate was 3.3 hours: the median step matched the timed estimate, but other processes on the box slowed many steps) and peaked at 2.12 GB. Kill criteria (a) to (c) did not fire (first 10 steps 35.5 minutes, loss fell, memory under 3.5 GB). Test accuracy 185/200 = 92.5% (Wilson 88.0 to 95.4). Addendum, post hoc and labeled so: the temperature refit in `calibrate.py` uses the 200 calibration messages (unused until then) and is applied to the stored test probabilities; the protocol's "released temperature stays" held for the accuracy run. Details: `README.md`.
