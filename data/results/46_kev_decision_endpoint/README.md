# Probe 46: Kev-4B through llama.cpp's decision endpoint on the Meridian routing test

Question: how accurate and how fast is an open decision model (one forward pass, a probability per option, no generated text) on Meridian's 200 test messages, with no training labels, on a laptop? And how much does the order or wording of the options move its answers?

Run 24 December 2026 on an Apple M2 laptop (4 performance and 4 efficiency cores, 24 GB). llama.cpp 1.2.0 from Homebrew (build 13368, commit 7b923e60a), endpoint `/v1/systemone` (added in llama.cpp PR #29818, 2 October 2026). Model `ggml-org/Kev-4B-GGUF`, file `Kev-4B-Q4_K_M.gguf` (2.81 GiB, Apache-2.0); the cached file's SHA-256 equals the value Hugging Face publishes (`33ae6b18...a19eff9`). One request at a time, prompt cache off (the server's default for decision models). Each request sends the message as the state and one `choice` question whose eight options are the route names with the descriptions in `data/route_descriptions.json` (about 280 input tokens). No labeled Meridian example is used. No protocol was pre-registered: this is a descriptive run.

## Results

| Condition | Device | Correct of 200 | Wilson 95% | Median time per message |
|---|---|---|---|---|
| Routes in alphabetical order (original) | M2 GPU (Metal) | 174 (87.0%) | 81.6 to 91.0 | 1.3 s |
| Routes in reverse order | M2 GPU (Metal) | 179 (89.5%) | 84.5 to 93.0 | not used (see limits) |
| Descriptions reworded, original order | M2 GPU (Metal) | 177 (88.5%) | 83.3 to 92.2 | not used (see limits) |
| Original | M2 CPU, 4 threads, no GPU | 83 of the first 89 | see below | 9.6 s (33 messages at low load) |

- **Option order and wording.** Reversing the order changed the top answer on 8 of 200 messages (4%); rewording the descriptions changed it on 8 (4%); 2 messages changed under both, so 14 (7%) changed under at least one edit. Six of the eight reversal flips had a gap below 0.1 between the top two routes. Reversal fixed 6 answers and broke 1; an exact McNemar test on 6 against 1 gives p = 0.125, so the accuracy difference is not detectable at this test size.
- **CPU against GPU.** On the 89 messages the CPU run finished, CPU and Metal gave the same top answer on all 89; the probabilities differed by at most 0.031.
- **Speed.** `llama-bench` on the same file processes a 280-token prompt at about 44 tokens per second on 4 CPU threads, 47 on 8 threads, and 251 on Metal. Served, that is about 9.6 s per message on the CPU (8.6 to 10.7 s over the 33 cleanly timed messages) and 1.3 s on Metal (p95 1.5 s). At 9.6 s, one million decisions take about 2,700 CPU machine-hours.
- **Errors.** 14 of the 26 errors (original order) are messages sent to `out_of_scope`: the model predicted that route 39 times against 25 true. Rebooking requests account for 10 errors.
- **Confidence.** Keeping only answers whose top probability is at least 0.7 keeps 126 of 200 messages, and 123 of those are correct (97.6%, Wilson 93.2 to 99.2); the other 74 would go to a fallback.

For comparison on the same 200 messages, from earlier runs in this repo: matching messages to the same route descriptions with bge-small embeddings, also with no labels, gets 118 (59.0%) in milliseconds; Qwen3-1.7B constrained to the route names gets 152 (76.0%) at 4.5 s per message on a 4-core server (probe 39); a logistic regression head on bge-small embeddings trained on 800 labeled messages gets 194 (97.0%) at about 12 ms.

## Limits

- One run per condition, one test set of 200 synthetic messages from one generator, and one prompt design (the route descriptions as option descriptions, the question "Which department should handle this customer message?"). The reworded descriptions were written for this probe and are kept in `run_kev.py`.
- The CPU run was stopped after 89 messages. During the run, two Chrome renderer processes on the same laptop used up to about seven cores in bursts, and some messages took 25 to 103 s. llama.cpp's own threads put the 1-minute load average at 6 to 9, so the latency figure uses only the 33 messages timed at a load below 10. The CPU accuracy covers 89 messages only; the Metal run covers all 200 and agreed with the CPU on every message both ran.
- The same browser load may have slowed the later Metal conditions (median 1.6 and 1.7 s, p95 up to 2.7 s); the Metal time quoted above comes from the original condition, timed first.
- 4-bit quantization only. The Q8_0 and BF16 files were not run.

## Files

- `run_kev.py`: sends the 200 test messages under one condition; usage in its docstring. Start the server first: `llama serve -hf ggml-org/Kev-4B-GGUF:Q4_K_M --port 8092` (add `--device none -ngl 0 -t 4` for CPU only).
- `analyze.py`: prints the tables above from `raw/` (`python3 analyze.py`); output in `analysis.out`.
- `raw/`: predictions per message for each run (with probabilities, time and load), and the two server logs.
