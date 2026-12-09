"""Probe 41b: learning curve (k = 1..100 anchors per route; 100 = all 800 training messages) and why nearest-anchor is weak.
Run from the repo root: PYTHONPATH=. python data/results/41_anchor_ladder/probe2.py"""
import json, numpy as np, collections
from sklearn.linear_model import LogisticRegression
import meridian as m
E = m.cached_embeddings("bge-small"); tr, te = m.load("train"), m.load("test")
Xtr, Xte = E["train"], E["test"]; ytr = np.array([r["label"] for r in tr]); yte = np.array([r["label"] for r in te])
routes = sorted(set(ytr)); scen = np.array([r["scenario"] for r in tr]); tscen = {r["scenario"] for r in te}
print("train scenarios", len(set(scen)), "test scenarios", len(tscen), "overlap", len(set(scen) & tscen), flush=True)
def draw(k, seed):
    rng = np.random.default_rng(seed); idx = []
    for c in routes:
        pool = np.where(ytr == c)[0]; sc = sorted(set(scen[pool])); rng.shuffle(sc)
        for s in sc[:k]: idx.append(rng.choice(pool[scen[pool] == s]))
    return np.array(idx)
def nn(S, ya): return np.array([routes[int(np.argmax([S[i, ya == c].max() for c in routes]))] for i in range(len(yte))])
out = {}
for k in (1, 3, 8, 16, 32):
    seeds = range(5); r = {"max": [], "proto": [], "lr": []}
    for sd in seeds:
        idx = draw(k, sd); A, ya = Xtr[idx], ytr[idx]
        r["max"].append(int((nn(Xte @ A.T, ya) == yte).sum()))
        P = np.stack([A[ya == c].mean(0) for c in routes]); P /= np.linalg.norm(P, axis=1, keepdims=True)
        r["proto"].append(int((np.array(routes)[np.argmax(Xte @ P.T, 1)] == yte).sum()))
        r["lr"].append(int((LogisticRegression(C=100, max_iter=2000).fit(A, ya).predict(Xte) == yte).sum()))
    out[k] = r; print(k, {n: f"{np.mean(v)/2:.1f}" for n, v in r.items()}, flush=True)
# all 800 (one run)
S = Xte @ Xtr.T; pred_nn = nn(S, ytr)
P = np.stack([Xtr[ytr == c].mean(0) for c in routes]); P /= np.linalg.norm(P, axis=1, keepdims=True)
pred_pr = np.array(routes)[np.argmax(Xte @ P.T, 1)]
pred_lr = LogisticRegression(C=1, max_iter=2000).fit(Xtr, ytr).predict(Xte)
out["all"] = {"max": int((pred_nn == yte).sum()), "proto": int((pred_pr == yte).sum()), "lr": int((pred_lr == yte).sum())}
print("all 800:", {n: f"{v/2:.1f}" for n, v in out["all"].items()}, flush=True)
# diagnosis at k=8, seed 0: where is nearest-anchor wrong
idx = draw(8, 0); A, ya = Xtr[idx], ytr[idx]; S8 = Xte @ A.T
pm = nn(S8, ya); P8 = np.stack([A[ya == c].mean(0) for c in routes]); P8 /= np.linalg.norm(P8, axis=1, keepdims=True)
pp = np.array(routes)[np.argmax(Xte @ P8.T, 1)]
print("k=8 seed0: nearest wrong", int((pm != yte).sum()), "prototype wrong", int((pp != yte).sum()), "nearest wrong and prototype right", int(((pm != yte) & (pp == yte)).sum()))
print("top nearest-anchor confusions:", collections.Counter((a, b) for a, b in zip(yte[pm != yte], pm[pm != yte])).most_common(5))
best_in = np.array([S8[i, ya == yte[i]].max() for i in range(len(yte))]); best_out = np.array([max(S8[i, ya == c].max() for c in routes if c != yte[i]) for i in range(len(yte))])
print("mean cosine to best same-route anchor", round(float(best_in.mean()), 3), "to best other-route anchor", round(float(best_out.mean()), 3))
print("mean cosine to own-route prototype", round(float(np.mean([Xte[i] @ P8[routes.index(yte[i])] for i in range(len(yte))])), 3), "best other prototype", round(float(np.mean([max(Xte[i] @ P8[j] for j, c in enumerate(routes) if c != yte[i]) for i in range(len(yte))])), 3))
json.dump(out, open("data/results/41_anchor_ladder/results2.json", "w"))
