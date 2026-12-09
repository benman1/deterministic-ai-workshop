# Quantization levels and model sizes on the Meridian routing task

Hetzner Xeon Skylake, 4 cores, llama.cpp b12318, one request at a time, 200 test messages, closed list of 8 routes (`json_schema`). Written by `gguf_levels/summarize.py`. The prompt was written for Qwen3 and not tuned for LFM2.5, so the LFM2.5 rows are a floor; the 2.6B row is invalid (empty replies).

| Model | Level | Size GB | Reply tok/s | Correct of 200 | Wilson 95% | Parse fails | Median (p95) s | Note |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B F16 | 16-bit | 1.51 | 21.59 | 82 (41.0%) | 34.4 to 47.9% | 0 | 2.5 (2.7) |  |
| Qwen3-0.6B Q8_0 | 8-bit | 0.8 | 31.97 | 79 (39.5%) | 33.0 to 46.4% | 0 | 2.5 (3.0) |  |
| Qwen3-0.6B Q4_K_M | 4-bit | 0.48 | 42.56 | 76 (38.0%) | 31.6 to 44.9% | 0 | 1.6 (1.7) |  |
| Qwen3-1.7B F16 | 16-bit | 4.07 | 9.34 | 156 (78.0%) | 71.8 to 83.2% | 0 | 7.5 (7.9) |  |
| Qwen3-1.7B Q8_0 | 8-bit | 2.17 | 13.17 | 153 (76.5%) | 70.2 to 81.8% | 0 | 7.2 (7.9) |  |
| Qwen3-1.7B Q4_K_M | 4-bit | 1.28 | 18.38 | 152 (76.0%) | 69.6 to 81.4% | 0 | 4.5 (4.9) | chosen for the lab |
| Qwen3-1.7B Q8_0 (official file) | 8-bit | 1.83 | 13.11 | 155 (77.5%) | 71.2 to 82.7% | 0 | 7.1 (7.8) |  |
| LFM2.5-350M Q8_0 | 8-bit | 0.38 | 56.37 | 56 (28.0%) | 22.2 to 34.6% | 0 | 1.5 (8.1) |  |
| LFM2.5-350M Q4_K_M | 4-bit | 0.23 | 79.13 | 64 (32.0%) | 25.9 to 38.8% | 0 | 0.9 (6.2) |  |
| LFM2.5-1.2B Q8_0 | 8-bit | 1.25 | 8.84 | 68 (34.0%) | 27.8 to 40.8% | 0 | 4.8 (12.9) | speed spread +/- 9.0, unreliable |
| LFM2.5-1.2B Q4_K_M | 4-bit | 0.73 | 27.87 | 74 (37.0%) | 30.6 to 43.9% | 0 | 2.7 (7.7) | speed from the rerun; first run 1.92 reply tok/s was noise |
| LFM2.5-1.2B QAD Q4_0 (vendor) | 4-bit | 0.7 | 26.75 | 85 (42.5%) | 35.9 to 49.4% | 18 | 4.3 (19.1) | quantization-aware distillation |
| LFM2.5-2.6B Q4_K_M | 4-bit | 1.67 | 11.29 | 0 (0.0%) | 0.0 to 1.9% | 200 | 8.2 (56.9) | invalid: empty replies, token budget used before an answer |
