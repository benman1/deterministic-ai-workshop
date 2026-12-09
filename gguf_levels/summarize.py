"""Build the quantization-level table from saved predictions, server logs and the recorded llama-bench speeds.

    python3 summarize.py        writes ../data/results/28_gguf_levels/summary.json and ../RESULTS_gguf_levels.md

Accuracy: correct routes out of the 200 Meridian test messages (triage_test.json), PARSE_FAIL counts as wrong, Wilson 95% interval.
Time per message: median and 95th percentile of "total time" lines in each server log.
Speeds and file sizes are entered below because the llama-bench output of 12 November was printed to a terminal, not logged; the LFM and
1.7B rows can be checked against raw/run17_*.log, raw/run_lfm.log and raw/bench_lfm12_q4_again.log.
"""
import json, math, re
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE.parent / "data" / "results" / "28_gguf_levels"; RAW = OUT / "raw"
test = json.load(open(HERE / "triage_test.json"))["test"]; label = {r["id"]: r["label"] for r in test}
# name, family, params_b, level, file stem (as in raw/), size bytes, prompt tok/s, reply tok/s, note
ROWS = [
 ("Qwen3-0.6B F16", "Qwen3", 0.6, "16-bit", "Qwen3-0.6B-f16", 1509347264, 140.81, 21.59, ""),
 ("Qwen3-0.6B Q8_0", "Qwen3", 0.6, "8-bit", "Qwen3-0.6B-own-Q8_0", 804753344, 129.76, 31.97, ""),
 ("Qwen3-0.6B Q4_K_M", "Qwen3", 0.6, "4-bit", "Qwen3-0.6B-own-Q4_K_M", 484219840, 244.82, 42.56, ""),
 ("Qwen3-1.7B F16", "Qwen3", 1.7, "16-bit", "Qwen3-1.7B-f16", 4069679008, 48.50, 9.34, ""),
 ("Qwen3-1.7B Q8_0", "Qwen3", 1.7, "8-bit", "Qwen3-1.7B-own-Q8_0", 2165039008, 42.25, 13.17, ""),
 ("Qwen3-1.7B Q4_K_M", "Qwen3", 1.7, "4-bit", "Qwen3-1.7B-own-Q4_K_M", 1282439072, 81.83, 18.38, "chosen for the lab"),
 ("Qwen3-1.7B Q8_0 (official file)", "Qwen3", 1.7, "8-bit", "Qwen3-1.7B-Q8_0", 1834426016, 42.49, 13.11, ""),
 ("LFM2.5-350M Q8_0", "LFM2.5", 0.35, "8-bit", "LFM2.5-350M-Q8_0", 379217632, 201.58, 56.37, ""),
 ("LFM2.5-350M Q4_K_M", "LFM2.5", 0.35, "4-bit", "LFM2.5-350M-Q4_K_M", 229312224, 290.11, 79.13, ""),
 ("LFM2.5-1.2B Q8_0", "LFM2.5", 1.2, "8-bit", "LFM2.5-1.2B-Instruct-Q8_0", 1246253888, 39.09, 8.84, "speed spread +/- 9.0, unreliable"),
 ("LFM2.5-1.2B Q4_K_M", "LFM2.5", 1.2, "4-bit", "LFM2.5-1.2B-Instruct-Q4_K_M", 730895168, 119.24, 27.87, "speed from the rerun; first run 1.92 reply tok/s was noise"),
 ("LFM2.5-1.2B QAD Q4_0 (vendor)", "LFM2.5", 1.2, "4-bit", "LFM2.5-1.2B-Instruct-QAD-Q4_0", 695755488, 90.96, 26.75, "quantization-aware distillation"),
 ("LFM2.5-2.6B Q4_K_M", "LFM2.5", 2.6, "4-bit", "LFM2.5-2.6B-Q4_K_M", 1674455040, 47.76, 11.29, "invalid: empty replies, token budget used before an answer"),
]
def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(100 * (c - h), 1), round(100 * (c + h), 1)
out = []
for name, fam, params, level, stem, size, pp, tg, note in ROWS:
    preds = json.load(open(RAW / f"preds_{stem}.gguf.json")); k = sum(preds[i] == label[i] for i in label); n = len(label)
    t = sorted(float(x) for x in re.findall(r"total time =\s+([0-9.]+) ms", (RAW / f"server_{stem}.gguf.log").read_text()))
    lo, hi = wilson(k, n)
    out.append({"model": name, "family": fam, "params_b": params, "level": level, "size_gb": round(size / 1e9, 2), "prompt_tok_s": pp, "reply_tok_s": tg,
                "correct": k, "n": n, "acc_pct": round(100 * k / n, 1), "wilson_lo": lo, "wilson_hi": hi, "parse_fail": sum(v == "PARSE_FAIL" for v in preds.values()),
                "median_s": round(t[len(t) // 2] / 1000, 1), "p95_s": round(t[int(len(t) * .95)] / 1000, 1), "note": note})
json.dump({"hardware": "Hetzner Xeon Skylake 4 cores, load below 1", "runtime": "llama.cpp b12318", "task": "200 Meridian test messages, notebook 05 slow-tier prompt, json_schema constrained",
           "rows": out}, open(OUT / "summary.json", "w"), indent=1)
lines = ["# Quantization levels and model sizes on the Meridian routing task", "",
         "Hetzner Xeon Skylake, 4 cores, llama.cpp b12318, one request at a time, 200 test messages, closed list of 8 routes (`json_schema`). Written by `gguf_levels/summarize.py`. The prompt was written for Qwen3 and not tuned for LFM2.5, so the LFM2.5 rows are a floor; the 2.6B row is invalid (empty replies).", "",
         "| Model | Level | Size GB | Reply tok/s | Correct of 200 | Wilson 95% | Parse fails | Median (p95) s | Note |", "|---|---|---|---|---|---|---|---|---|"]
for r in out:
    lines.append(f"| {r['model']} | {r['level']} | {r['size_gb']} | {r['reply_tok_s']} | {r['correct']} ({r['acc_pct']}%) | {r['wilson_lo']} to {r['wilson_hi']}% | {r['parse_fail']} | {r['median_s']} ({r['p95_s']}) | {r['note']} |")
(HERE.parent / "RESULTS_gguf_levels.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
