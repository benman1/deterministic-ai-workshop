"""Probe 34 step 3: the small tier on the new messages, trained exactly as probe 31 (bge-small embeddings, logistic regression per decision, seed-31 training split).
Writes head_outputs.jsonl and nli.jsonl for the test scenarios. Run: python -u small.py"""
import json, sys, time, torch
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, AutoModelForSequenceClassification
P31 = "../31_agent_step_cascade/"
TR = json.load(open(P31 + "scenarios.json"))["train"]; E = np.load(P31 + "embeddings.npz")["train"]
T = json.load(open("scenarios.json"))["test"]
LAB = dict(ref=["first", "second"], reason=["airline", "customer", "not_stated"], conflict=["no", "yes"])
heads = {}
for d, labs in LAB.items():
    rows = [i for i, r in enumerate(TR) if d != "ref" or r["two"]]
    heads[d] = LogisticRegression(C=10, max_iter=3000).fit(E[rows], np.array([labs.index(TR[i]["gold"][d]) for i in rows]))
m = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu"); X = m.encode([r["text"] for r in T], normalize_embeddings=True, batch_size=32)
np.savez("embeddings.npz", test=X)
out = []
for i, r in enumerate(T):
    rec = dict(id=r["id"], split="test")
    for d, labs in LAB.items():
        p = heads[d].predict_proba(X[i:i + 1])[0]; rec[d] = dict(pred=labs[int(p.argmax())], conf=float(p.max()), probs=[float(x) for x in p])
    out.append(rec)
open("head_outputs.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in out))
for d in LAB:
    rows = [(r, o) for r, o in zip(T, out) if d != "ref" or r["two"]]
    print(f"test head {d:9s} accuracy {np.mean([o[d]['pred'] == r['gold'][d] for r, o in rows]):.3f} on {len(rows)} (probe 31 phrase-bank messages: see its README)", flush=True)
torch.set_num_threads(2); M = "cross-encoder/nli-deberta-v3-base"; tok = AutoTokenizer.from_pretrained(M); nli = AutoModelForSequenceClassification.from_pretrained(M).eval()
ENT = [i for i, l in nli.config.id2label.items() if l == "entailment"][0]
with open("nli.jsonl", "w") as f:
    for b in range(0, len(T), 32):
        ch = T[b:b + 32]; enc = tok([r["text"] for r in ch], ["The airline cancelled the flight."] * len(ch), padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad(): e = nli(**enc).logits.softmax(-1)[:, ENT].tolist()
        for r, x in zip(ch, e): f.write(json.dumps(dict(id=r["id"], split="test", nli_entail=x)) + "\n")
print("SMALL DONE", flush=True)
