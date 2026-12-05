import json, time, numpy as np, sys
sys.path.insert(0, "."); from scenarios import outcome
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
D = json.load(open("scenarios.json")); t = time.time()
m = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
E = {s: m.encode([r["text"] for r in rows], normalize_embeddings=True, batch_size=64) for s, rows in D.items()}
print("embedded in", round(time.time() - t), "s", flush=True)
np.savez("embeddings.npz", **E)
y = {s: np.array([r["truth"] == "airline" for r in rows]) for s, rows in D.items()}
clf = LogisticRegression(C=10, max_iter=2000).fit(E["train"], y["train"])
for s in ("cal", "test"):
    p = clf.predict_proba(E[s])[:, 1]; pred = p > 0.5; rows = D[s]
    wrong = pred != y[s]
    cons = np.array([outcome(r["days"], r["flex"], bool(pr)) != r["gold_outcome"] for r, pr in zip(rows, pred)])
    feed = np.array([r["feed"] is not None for r in rows]); amb = np.array([r["ambiguous"] for r in rows])
    print(s, "wrong", wrong.sum(), "of", len(rows), "| consequential", cons.sum(), "| feed-blind consequential", (cons & ~feed).sum(),
          "| wrong among ambiguous", (wrong & amb).sum(), "of", amb.sum(), "| wrong among stated", (wrong & ~amb).sum(), "of", (~amb).sum())
