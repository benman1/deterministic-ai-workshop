# Probe 40: Ollama and llama.cpp on the same file, same schema (9 Dec 2026)

Question: is Ollama faster, or better at schema-constrained output, than llama.cpp's server? Same GGUF (Qwen3-0.6B Q8_0, SHA-256 starts 9465e63a, Apache-2.0) on the 4-core server (idle, load 0.07), llama.cpp b12318 (`response_format` json_schema) against Ollama 0.32.15 (`format` = the same schema, created from the file with `FROM ./model.gguf`), temperature 0, thinking off, 12 refund cases cycled twice per engine, 64 token cap. `probe.py` is the script; `run24.log` is the output (one line per request).

Result (n = 24 per engine, first request of each excluded from the medians because it includes model load):

| | llama.cpp b12318 | Ollama 0.32.15 |
|---|---|---|
| Replies that parse against the schema | 24 of 24 | 24 of 24 |
| Median wall time per request | 0.83 s | 0.78 s |
| Median generation speed (each engine's own timing) | 19.9 tokens/s | 23.4 tokens/s |
| Same label on the same case | 22 of 24 | |

Reading: no difference in constrained-output validity on this task. Ollama was 6% faster in wall time and 18% faster in generation speed in one run on one model and one machine, which is a direction and not a claim; the two engines also use different chat templates and builds, and 2 of 24 labels differ. Not measured: a larger model, GPU, longer prompts, a schema with nested objects, or the failure rate of either engine on hard schemas.

## Second probe: does constrained generation slow llama.cpp down? (9 Dec 2026)

Question: a recollection that llama.cpp with constrained output ran at about 0.1x the speed of unconstrained. Same Qwen3-0.6B Q8_0 file, same 4-core server (idle), llama.cpp b12318 and b13101 (the newest release that day) and Ollama 0.32.15, temperature 0, thinking off, 10 requests per cell, 120 cells. Four conditions: free text (JSON asked for in the prompt), a one-enum schema, a nested schema (enum, array, integer range, string with maxLength, boolean) and a hard schema (regex pattern, anyOf, array of objects). `probe2.py` is the script (the sed that raised the token cap to 300 also changed the schema `maxLength` 120 to 300), `run2.log` the output. Speed is each engine's own generation timing; ratio is median constrained over median free text for the same engine.

| Condition | b12318 tok/s (ratio) | b13101 tok/s (ratio) | Ollama tok/s (ratio) |
|---|---|---|---|
| free text | 28.2 (1.00) | 27.8 (1.00) | 29.2 (1.00) |
| one-enum schema | 29.0 (1.02) | 28.8 (1.04) | 32.5 (1.11) |
| nested schema | 27.6 (0.98) | 28.4 (1.02) | 27.6 (0.95) |
| hard schema (regex, anyOf) | 26.1 (0.92) | 25.9 (0.93) | 25.6 (0.88) |

All 120 replies parsed as JSON. Reading: on this model, constrained generation costs 0 to 12% of generation speed on all three engines, nowhere near 10x. Not measured: models with a larger vocabulary (Qwen3 has about 150,000 tokens, so this is already a large one), GPU, grammars written by hand in GBNF, very deep or recursive schemas, and a long grammar over thousands of output tokens.

## Third probe: hand-written GBNF grammar files (9 Dec 2026)

Same file, machine and prompts as the second probe; llama.cpp b13101 only (b12318 was no longer on the server). The grammar goes in the request's `grammar` field as GBNF text (`probe3_gbnf.py`, `run3_gbnf.log`). Two grammars: one that allows only the three outcome words in a JSON object, and one that spells out the five-field JSON of the nested schema (enum, list of up to three rule ids, 0 to 100 integer, string up to 160 characters, boolean). 10 requests per condition, median generation speed: free text 27.6 tokens/s, enum grammar 28.4 (1.03x), five-field grammar 27.8 (1.01x). All 20 constrained replies parsed as JSON. Not measured: recursive grammars, grammars with long character-class repetitions over thousands of tokens, other models.
