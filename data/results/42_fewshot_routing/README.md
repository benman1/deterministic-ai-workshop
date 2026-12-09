# Probe 42: examples in the prompt for the generative model

Model: Qwen3-1.7B Q8_0 (Apache-2.0), llama.cpp, 4 CPU threads, Hetzner box. Task: route Meridian messages to 8 routes; 40 test messages (every 5th of the 200), 5 per route. Examples: 1 or 2 per route taken from the training set (shots.json, seed 0). Script: fewshot_bench.py.

| Examples per route | Correct | Accuracy | Median time per message | Prompt tokens (median) |
|---|---|---|---|---|
| 0 | 30 of 40 | 75.0% | 7.0 s | 230 |
| 1 | 29 of 40 | 72.5% | 14.8 s | 561 |
| 2 | 30 of 40 | 75.0% | 23.2 s | 914 |

0 parse failures in all three. One answer is 2.5 points on 40 messages, so the three accuracies do not differ. Examples in the prompt bought no accuracy and tripled the time. Not run: 4 or more examples per route, the full 200 messages, reasoning-first prompting.
