# %% Listing 1.1: Finish rate of a chain of steps
import numpy as np

for p in (0.90, 0.95, 0.99):
    row = {n: round(p**n, 3) for n in (6, 10, 20)}
    print(p, row)

rng = np.random.default_rng(1)
runs = rng.random((10_000, 10)) < 0.90
print("simulated finish rate:", runs.all(axis=1).mean())

# %% Listing 1.2: A chain where a wrong step can be repaired
e = 0.10

def p_right(n, r):
    pi = r / (r + e)
    return pi + (1 - pi) * (1 - e - r) ** n

for r in (0.0, 0.10, 0.30, 0.50):
    at_ten = round(p_right(10, r), 3)
    limit = round(p_right(1000, r), 2)
    print(r, at_ten, limit)

# %% Listing 1.3: Loading the Meridian messages
import json
import urllib.request
from collections import Counter

URL = ("https://raw.githubusercontent.com/benman1/"
       "deterministic-ai-workshop/main/data/meridian_triage.jsonl")
rows = [json.loads(l) for l in urllib.request.urlopen(URL)]
splits = ("train", "calibration", "test")
by = {s: [r for r in rows if r["split"] == s] for s in splits}
labels = sorted({r["label"] for r in rows})
grp = {s: {(r["label"], r["scenario"]) for r in v} for s, v in by.items()}
assert not grp["train"] & grp["test"]
assert not grp["calibration"] & (grp["train"] | grp["test"])
print({s: len(v) for s, v in by.items()})
print({s: len(g) for s, g in grp.items()})
print(Counter(r["label"] for r in by["test"]))

# %% Listing 1.4: The fast tier, embeddings plus logistic regression
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu",
                          revision=REV)

def embed(part):
    texts = [r["text"] for r in part]
    return enc.encode(texts, normalize_embeddings=True)

X = {s: embed(v) for s, v in by.items()}
y = {s: np.array([labels.index(r["label"]) for r in v])
     for s, v in by.items()}
clf = LogisticRegression(C=1, max_iter=1000).fit(X["train"], y["train"])
pred = clf.predict(X["test"])
print("correct:", int((pred == y["test"]).sum()), "of", len(pred))

# %% Listing 1.5: Time to answer one message
import time

times = []
for r in by["test"][:100]:
    t0 = time.perf_counter()
    v = enc.encode([r["text"]], normalize_embeddings=True)
    clf.predict(v)
    times.append((time.perf_counter() - t0) * 1000)
print("median ms per message:", round(float(np.median(times))))

# %% Listing 1.6: Escalating the least confident messages
proba = {s: clf.predict_proba(X[s]) for s in ("calibration", "test")}
top = {s: p.max(axis=1) for s, p in proba.items()}
tau = np.percentile(top["calibration"], 9)
fast = top["test"] >= tau
ok = pred == y["test"]
print("threshold:", round(float(tau), 3))
print("fast tier answers:", int(fast.sum()),
      "correct:", int(ok[fast].sum()))
print("escalated:", int((~fast).sum()),
      "fast tier correct on them:", int(ok[~fast].sum()))

# %% Listing 1.7: The slow tier, recorded answers of a hosted model
BASE = ("https://raw.githubusercontent.com/benman1/"
        "deterministic-ai-workshop/main/data/llm/")

def fetch(name):
    return urllib.request.urlopen(BASE + name)

idmap = json.load(fetch("test_id_map.json"))
answers = [json.loads(l) for l in fetch("test_haiku_answers.jsonl")]
said = {idmap[a["id"]]: a["route"] for a in answers}
hosted = np.array([labels.index(said[r["id"]]) for r in by["test"]])
print("hosted model correct:", int((hosted == y["test"]).sum()), "of 200")

# %% Listing 1.8: Comparing the fast tier, the hosted model and the cascade
casc = np.where(fast, pred, hosted)
calls = round(1000 * (~fast).mean())
systems = {"fast tier alone": (pred, 0),
           "hosted model alone": (hosted, 1000),
           "cascade": (casc, calls)}
for name, (p, n_calls) in systems.items():
    right = int((p == y["test"]).sum())
    print(f"{name:20s} {right:4d} of 200 {n_calls:5d} calls per 1000")

# %% Listing 1.9: Tracing the four least confident messages
for i in np.argsort(top["test"])[:4]:
    r = by["test"][i]
    where = "fast tier" if fast[i] else "escalated"
    print(r["id"], "|", where, "| true:", r["label"])
    print("  fast:", labels[pred[i]], round(float(top["test"][i]), 2),
          "| hosted:", labels[hosted[i]])
    print("  ", r["text"][:60])
