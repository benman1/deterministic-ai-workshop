"""Probe 31: measured CPU time of the small tier on this machine (batch 1, 200 test messages): bge-small embedding + three heads, and the entailment checker. Prints the load average."""
import json, os, time, statistics, torch
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(2)
D = json.load(open("scenarios.json"))["test"][:200]
m = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
ts = []
for r in D:
    t = time.perf_counter(); m.encode([r["text"]], normalize_embeddings=True); ts.append((time.perf_counter() - t) * 1000)
print(f"embedding, batch 1: median {statistics.median(ts):.1f} ms, p95 {sorted(ts)[190]:.1f} ms")
M = "cross-encoder/nli-deberta-v3-base"; tok = AutoTokenizer.from_pretrained(M); nli = AutoModelForSequenceClassification.from_pretrained(M).eval(); ts = []
for r in D:
    enc = tok([r["text"]], ["The airline cancelled the flight."], return_tensors="pt"); t = time.perf_counter()
    with torch.no_grad(): nli(**enc)
    ts.append((time.perf_counter() - t) * 1000)
print(f"entailment checker, batch 1: median {statistics.median(ts):.1f} ms, p95 {sorted(ts)[190]:.1f} ms")
print("load average", os.getloadavg())
