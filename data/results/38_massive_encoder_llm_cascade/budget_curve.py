"""Exploratory: encoder accuracy against labeled examples per intent. Run: python -u budget_curve.py"""
import json, random, time
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
H = Path(__file__).parent
D = json.loads((H / "data.json").read_text()); IDX = {k: i for i, k in enumerate(D["intents"])}
llm = {}
for j in map(json.loads, (H / "llm_answers.jsonl").read_text().splitlines()): llm[(j["lang"], j["id"])] = j["answer"]
out = {}
for l in D["locales"]:
    z = np.load(H / f"enc_{l}.npz"); Xtr, Xte = z["tr"].astype("float32"), z["te"].astype("float32")
    ytr = np.array([IDX[y] for _, _, y in D[l]["train"]]); yte = np.array([IDX[y] for _, _, y in D[l]["test"]])
    ids = [i for i, _, _ in D[l]["test"]]
    la = np.array([IDX.get(llm[(l, i)], -1) for i in ids]); out[l] = {"llm": float((la == yte).mean())}
    per = {}
    for i, y in enumerate(ytr): per.setdefault(int(y), []).append(i)
    for k in (10, 25, 50, 100, 190):
        accs = []
        for seed in range(3):
            r = random.Random(100 + seed); sub = sorted(i for ys in per.values() for i in r.sample(ys, min(k, len(ys))))
            clf = LogisticRegression(C=10, max_iter=1000).fit(Xtr[sub], ytr[sub]); accs.append(float((clf.predict(Xte) == yte).mean()))
        out[l][k] = accs; print(f"{l} k={k} n_train~{len(sub)} acc {np.mean(accs):.3f} (seeds {[round(a,3) for a in accs]}) llm {out[l]['llm']:.3f}", flush=True)
json.dump(out, open(H / "budget_curve.json", "w"), indent=1)
