"""Probe 41: anchors against prototype against logistic head, same labeled examples, frozen bge-small.
Rungs: (a) route description (notebook 02: 118/200), (b) max cosine to k anchor messages, (c) mean of top-3 (kNN-style),
(d) mean-vector prototype, (e) logistic regression. Anchors = k messages per route from distinct scenarios, five seeds.
Run from the repo root: python data/results/41_anchor_ladder/probe.py"""
import json, numpy as np
from sklearn.linear_model import LogisticRegression
import meridian as m
E = m.cached_embeddings("bge-small"); tr, te = m.load("train"), m.load("test")
Xtr, Xte = E["train"], E["test"]
ytr = np.array([r["label"] for r in tr]); yte = np.array([r["label"] for r in te]); routes = sorted(set(ytr))
scen = np.array([r["scenario"] for r in tr])
def draw(k, seed):
    rng = np.random.default_rng(seed); idx = []
    for c in routes:
        pool = np.where(ytr == c)[0]; sc = sorted(set(scen[pool])); rng.shuffle(sc)
        for s in sc[:k]: idx.append(rng.choice(pool[scen[pool] == s]))
    return np.array(idx)
def score(pred): return int((pred == yte).sum())
out = {}
for k in (1, 3, 8, 16):
    res = {"max": [], "top3": [], "proto": [], "lr": []}
    for seed in range(5):
        idx = draw(k, seed); A, ya = Xtr[idx], ytr[idx]
        S = Xte @ A.T
        res["max"].append(score(np.array([routes[int(np.argmax([S[i, ya == c].max() for c in routes]))] for i in range(len(yte))])))
        res["top3"].append(score(np.array([routes[int(np.argmax([np.sort(S[i, ya == c])[-3:].mean() for c in routes]))] for i in range(len(yte))])))
        P = np.stack([A[ya == c].mean(0) for c in routes]); P /= np.linalg.norm(P, axis=1, keepdims=True)
        res["proto"].append(score(np.array(routes)[np.argmax(Xte @ P.T, 1)]))
        res["lr"].append(score(LogisticRegression(C=100, max_iter=2000).fit(A, ya).predict(Xte)))
    out[k] = res
    print(f"k={k:2d} per route | " + " | ".join(f"{n}: {np.mean(v)/2:.1f}% ({min(v)/2:.1f}-{max(v)/2:.1f})" for n, v in res.items()), flush=True)
json.dump(out, open("data/results/41_anchor_ladder/results.json", "w"))
