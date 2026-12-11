"""Probe 41c: examples of messages where the nearest anchor is wrong and the average is right (k=8 per route, seed 0, as probe2.py).
Run from the repo root: PYTHONPATH=. .venv/bin/python data/results/41_anchor_ladder/probe3.py"""
import numpy as np
import meridian as m
E = m.cached_embeddings("bge-small"); tr, te = m.load("train"), m.load("test")
Xtr, Xte = E["train"], E["test"]; ytr = np.array([r["label"] for r in tr]); yte = np.array([r["label"] for r in te])
routes = sorted(set(ytr)); scen = np.array([r["scenario"] for r in tr])
rng = np.random.default_rng(0); idx = []
for c in routes:
    pool = np.where(ytr == c)[0]; sc = sorted(set(scen[pool])); rng.shuffle(sc)
    for s in sc[:8]: idx.append(rng.choice(pool[scen[pool] == s]))
idx = np.array(idx); A, ya = Xtr[idx], ytr[idx]; S = Xte @ A.T
P = np.stack([A[ya == c].mean(0) for c in routes]); P /= np.linalg.norm(P, axis=1, keepdims=True)
nn_route = np.array([routes[int(np.argmax([S[i, ya == c].max() for c in routes]))] for i in range(len(yte))])
pr_route = np.array(routes)[np.argmax(Xte @ P.T, 1)]
print("nearest wrong", int((nn_route != yte).sum()), "| average wrong", int((pr_route != yte).sum()), "| nearest wrong, average right", int(((nn_route != yte) & (pr_route == yte)).sum()), "| nearest right, average wrong", int(((nn_route == yte) & (pr_route != yte)).sum()))
cands = [i for i in range(len(yte)) if nn_route[i] != yte[i] and pr_route[i] == yte[i]]
def gap(i):
    own = S[i, ya == yte[i]].max(); oth = S[i, ya == nn_route[i]].max(); return oth - own
for i in sorted(cands, key=gap, reverse=True)[:6]:
    j = np.where(ya == nn_route[i])[0][int(np.argmax(S[i, ya == nn_route[i]]))]; k = np.where(ya == yte[i])[0][int(np.argmax(S[i, ya == yte[i]]))]
    ownavg = float(Xte[i] @ P[routes.index(yte[i])]); othavg = float(Xte[i] @ P[routes.index(nn_route[i])])
    print(f"\nTEST [{yte[i]}]: {te[i]['text']}\n  nearest anchor is [{nn_route[i]}] cos {S[i, j]:.3f}: {tr[idx[j]]['text']}\n  best anchor of the true route cos {S[i, k]:.3f}\n  averages: true route {ownavg:.3f}, wrong route {othavg:.3f}")
# how often does the best anchor of the winning wrong route beat the right route's best anchor by less than 0.03
m_ = np.array([gap(i) for i in range(len(yte)) if nn_route[i] != yte[i]]); print("\nnearest-wrong: margin of the wrong anchor over the best right anchor: median", round(float(np.median(m_)), 3), "| share under 0.03:", round(float((m_ < 0.03).mean()), 2))
