"""Probe 31 step 1: embed every message (bge-small), train the three decision heads on the training split, write per-scenario head outputs
for calibration and test to head_outputs.jsonl, print head accuracy. Run: python -u heads.py"""
import json, sys, time
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
D = json.load(open("scenarios.json")); t = time.time()
m = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
E = {s: m.encode([r["text"] for r in rows], normalize_embeddings=True, batch_size=64) for s, rows in D.items()}
embed_s = {s: 0 for s in D}; print("embedded in", round(time.time() - t), "s", flush=True)
np.savez("embeddings.npz", **E)
LAB = dict(ref=["first", "second"], reason=["airline", "customer", "not_stated"], conflict=["no", "yes"])
heads = {}
for d, labs in LAB.items():
    rows = [i for i, r in enumerate(D["train"]) if d != "ref" or r["two"]]
    X = E["train"][rows]; y = np.array([labs.index(D["train"][i]["gold"][d]) for i in rows])
    heads[d] = LogisticRegression(C=10, max_iter=3000).fit(X, y)
out = []
for s in ("cal", "test"):
    P = {d: heads[d].predict_proba(E[s]) for d in LAB}
    for i, r in enumerate(D[s]):
        rec = dict(id=r["id"], split=s)
        for d, labs in LAB.items():
            p = P[d][i]; rec[d] = dict(pred=labs[int(p.argmax())], conf=float(p.max()), probs=[float(x) for x in p])
        out.append(rec)
with open("head_outputs.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r) + "\n")
for s in ("cal", "test"):
    for d in LAB:
        rows = [(r, o) for r, o in zip(D[s], [x for x in out if x["split"] == s]) if d != "ref" or r["two"]]
        acc = np.mean([o[d]["pred"] == r["gold"][d] for r, o in rows])
        print(f"{s} head {d:9s} accuracy {acc:.3f} on {len(rows)}")
