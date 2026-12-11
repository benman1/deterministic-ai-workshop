"""Rank correlation of accuracy with model size for the refund test (slide "Accuracy rose with size ...").
Points: nine free hosted models (reasoning allowed, 1,024 or 2,048 tokens) and the two local Qwen3 models (one word, 32 tokens).
Sizes are total parameters in billions (from the model pages). Spearman rho on log10(size) against the share of bookings right.
'Empty replies left out' divides by the replies that had text (nemotron-3-ultra: 111 of 111). Run: python3 hosted_size_correlation.py
Source of the counts: data/results/RESULTS_policy_llm.md (hosted table) and data/results/26_policy_llm/policy_llm_results.jsonl."""
import json, numpy as np
from pathlib import Path
from scipy.stats import spearmanr
rows = [json.loads(l) for l in open(Path(__file__).parent / "data/results/26_policy_llm/policy_llm_results.jsonl")]
ultra = [r for r in rows if "ultra" in r["model"]]
empty = [r for r in ultra if not r["reply"].strip()]
print(f"nemotron-3-ultra: {len(ultra)} calls, {len(empty)} empty; completion tokens of the empty ones: min {min(int(r['completion_tokens']) for r in empty)}, median {np.median([int(r['completion_tokens']) for r in empty])}, max {max(int(r['completion_tokens']) for r in empty)}; any at the token limit: {any(str(r['hit_token_limit']) == 'True' for r in empty)}")
H = [("LFM3 1.7B", 1.7, 135, 135), ("LFM2.5 2.6B", 2.6, 128, 134), ("nemotron-3-nano-omni 30B", 29, 134, 134), ("Flint 40B", 39.8, 135, 135), ("cohere north-mini 30B", 30, 135, 135),
     ("nemotron-3.5-lightning 31B", 31, 135, 135), ("nemotron-3.5-super 120B", 120, 135, 135), ("dots-3 288B", 288, 134, 134), ("nemotron-3-ultra 550B", 550, 111, 135)]
L = [("Qwen3 0.6B", 0.6, 104, 135), ("Qwen3 1.7B", 1.7, 105, 135)]
def run(pts, tag, drop_empty):
    x = [np.log10(p[1]) for p in pts]; y = [p[2] / (p[3] - (len(empty) if drop_empty and "ultra" in p[0] else 0)) for p in pts]
    r, p = spearmanr(x, y); print(f"{tag}: {len(pts)} models, Spearman rho {r:.2f}, p {p:.3f}")
run(H, "hosted only, empty replies counted wrong", False); run(H, "hosted only, empty replies left out", True)
run(H + L, "hosted and local, empty replies counted wrong", False); run(H + L, "hosted and local, empty replies left out", True)
