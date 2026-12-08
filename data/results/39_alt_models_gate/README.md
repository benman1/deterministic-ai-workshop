# Probe 39: two non-Chinese 3B models on the Meridian routing gate

Question: does a small model from another developer pass the same release gate as the lab's Qwen3-1.7B 4-bit build? Run 8 December 2026 on the Hetzner box (4 cores, llama.cpp b12318, one request at a time, 200 test messages, closed list of 8 routes via `json_schema`), with `gguf_levels/accuracy_bench.py` unchanged. No protocol was pre-registered: this is a descriptive comparison, not a test of a prediction.

| Model (Q4_K_M, official GGUF) | Licence tag | Size GB | Correct of 200 | Wilson 95% | Median s per message | Parse fails |
|---|---|---|---|---|---|---|
| Qwen3-1.7B (lab model, earlier run, reproduced) | Apache-2.0 | 1.28 | 152 (76.0%) | 69.6 to 81.4 | 4.5 | 0 |
| Granite 4.1 3B (IBM) | Apache-2.0 | 2.10 | 158 (79.0%) | 72.8 to 84.1 | 8.2 | 0 |
| Ministral 3 3B (Mistral) | Apache-2.0 | 2.15 | 180 (90.0%) | 85.1 to 93.4 | 22.3 | 0 |

Paired against Qwen3-1.7B (same 200 messages, exact McNemar): Granite 26 messages only it got right, 20 only Qwen got right, p = 0.46 (no difference). Ministral 37 against 9, p = 4.1e-05.

Limits: the prompt was written for Qwen3 (it appends `/no_think` for Qwen only) and not tuned for the others. Both alternatives have about twice Qwen3-1.7B's parameters, so this compares what a build can do at a similar 4-bit level, not models of equal size. Ministral's chat template sends about 764 prompt tokens per message against 226 for Granite, which is most of its 22 s. One test set of 200 synthetic messages from one generator, one run each at temperature 0. Hashes of both files match Hugging Face's published LFS values (`raw/alt_sha256.txt`).

Files: `analyze.py` (run `python3 analyze.py`), `analysis.out`, `raw/` (predictions, logs, hashes). The two GGUF files were deleted from the server after the run.
