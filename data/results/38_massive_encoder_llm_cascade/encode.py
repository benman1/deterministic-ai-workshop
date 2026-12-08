"""Embed with multilingual-e5-small, fit the heads, save probabilities. Run: python -u encode.py [LANG ...]  (all five if none).
Writes enc_<lang>.npz (float16 embeddings), probs_<lang>.npz (dev and test probabilities for encoder and encoder600) and encoder_summary.json."""
import json, sys, time, random
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
H = Path(__file__).parent
D = json.loads((H / "data.json").read_text()); INTENTS = D["intents"]; IDX = {k: i for i, k in enumerate(INTENTS)}
langs = sys.argv[1:] or D["locales"]
m = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
summary = json.loads((H / "encoder_summary.json").read_text()) if (H / "encoder_summary.json").exists() else {}

def embed(texts, label):
    t = time.time(); out = []
    for s in range(0, len(texts), 1024):
        out.append(m.encode(["query: " + x for x in texts[s:s + 1024]], batch_size=64, normalize_embeddings=True))
        print(f"  {label} {min(s + 1024, len(texts))}/{len(texts)} {round(time.time() - t)} s", flush=True)
    return np.concatenate(out)

for l in langs:
    t0 = time.time(); d = D[l]
    ytr = np.array([IDX[y] for _, _, y in d["train"]]); yde = np.array([IDX[y] for _, _, y in d["dev"]]); yte = np.array([IDX[y] for _, _, y in d["test"]])
    f = H / f"enc_{l}.npz"
    if f.exists():
        z = np.load(f); Xtr, Xde, Xte = z["tr"].astype("float32"), z["de"].astype("float32"), z["te"].astype("float32")
    else:
        Xtr = embed([u for _, u, _ in d["train"]], l + " train"); Xde = embed([u for _, u, _ in d["dev"]], l + " dev"); Xte = embed([u for _, u, _ in d["test"]], l + " test")
        np.savez_compressed(f, tr=Xtr.astype("float16"), de=Xde.astype("float16"), te=Xte.astype("float16"))
    best = None
    for C in (1, 10, 100):
        clf = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr); acc = float((clf.predict(Xde) == yde).mean())
        print(f"{l} C={C} dev acc {acc:.4f} ({round(time.time() - t0)} s)", flush=True)
        if best is None or acc > best[0]: best = (acc, C, clf)
    acc, C, clf = best
    r = random.Random(1); per = {}
    for i, y in enumerate(ytr): per.setdefault(int(y), []).append(i)
    sub = sorted(i for ys in per.values() for i in r.sample(ys, min(10, len(ys))))
    clf6 = LogisticRegression(C=C, max_iter=2000).fit(Xtr[sub], ytr[sub])
    P = dict(dev=clf.predict_proba(Xde), test=clf.predict_proba(Xte), dev600=clf6.predict_proba(Xde), test600=clf6.predict_proba(Xte))
    np.savez_compressed(H / f"probs_{l}.npz", **{k: v.astype("float32") for k, v in P.items()})
    summary[l] = dict(C=C, dev_acc=acc, test_acc=float((P["test"].argmax(1) == yte).mean()), dev_acc600=float((P["dev600"].argmax(1) == yde).mean()),
                      test_acc600=float((P["test600"].argmax(1) == yte).mean()), n_train=len(ytr), n_train600=len(sub), seconds=round(time.time() - t0))
    print(l, "->", summary[l], flush=True)
    (H / "encoder_summary.json").write_text(json.dumps(summary, indent=1))
