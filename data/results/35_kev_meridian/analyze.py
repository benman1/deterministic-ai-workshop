"""Analysis for probe 35. Run from the repo root: .venv/bin/python data/results/35_kev_meridian/analyze.py [armA.jsonl armB.jsonl]"""
import json, sys, numpy as np
from pathlib import Path
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, ".")
import meridian as m
HERE = Path("data/results/35_kev_meridian")
te = m.load("test"); tr = m.load("train"); ca = m.load("calibration")
_, ytr = m.texts_labels(tr); _, yca = m.texts_labels(ca); _, yte = m.texts_labels(te)
E = m.cached_embeddings("bge-small")
best = None
for C in (0.1, 1, 10, 100, 1000):
    clf = LogisticRegression(C=C, max_iter=2000).fit(E["train"], ytr)
    acc = (clf.predict(E["calibration"]) == yca).mean()
    if best is None or acc > best[0]: best = (acc, C, clf)
enc = best[2].predict(E["test"]); enc_ok = {r["id"]: bool(enc[i] == yte[i]) for i, r in enumerate(te)}
print(f"encoder bge-small + LR (C={best[1]}): {sum(enc_ok.values())}/{len(te)}")
def wilson(k, n):
    lo, hi = m.wilson(k, n); return lo, hi
def load(p): return [json.loads(l) for l in open(p)]
for arm, path in zip("AB", sys.argv[1:] or [HERE / "armA.jsonl"]):
    recs = load(path); n = len(recs)
    ok = np.array([r["pred"] == r["gold"] for r in recs]); bad = [r for r in recs if r["pred"] != r["gold"]]
    errors = sum(1 for r in recs if r["err"]); outside = sum(1 for r in recs if r["pred"] not in m.ROUTES)
    k = int(ok.sum()); lo, hi = wilson(k, n)
    clusters = m.cluster_ids([t for t in te if t["id"] in {r["id"] for r in recs}])
    clo, chi = m.cluster_bootstrap_ci(ok.astype(float), clusters)
    sec = np.array([r["sec"] for r in recs])
    print(f"\nArm {arm}: {k}/{n} = {k/n:.3f}  Wilson [{lo:.3f}, {hi:.3f}]  cluster bootstrap [{clo:.3f}, {chi:.3f}]")
    print(f"  failed requests {errors}, options outside the eight routes {outside}")
    print(f"  latency per request: median {np.median(sec):.2f} s, p95 {np.percentile(sec,95):.2f} s")
    only_enc = sum(1 for r in recs if enc_ok[r["id"]] and r["pred"] != r["gold"]); only_kev = sum(1 for r in recs if (not enc_ok[r["id"]]) and r["pred"] == r["gold"])
    p = binomtest(only_enc, only_enc + only_kev, 0.5).pvalue if only_enc + only_kev else 1.0
    print(f"  against the encoder on the same {n}: only encoder right {only_enc}, only Kev right {only_kev}, exact McNemar p {p:.4f}")
    pm = np.array([r["pmax"] for r in recs])
    print(f"  mean top probability: right {pm[ok].mean():.2f}, wrong {pm[~ok].mean():.2f}; wrong answers with top probability >= 0.7: {sum(1 for r in bad if r['pmax']>=0.7)} of {len(bad)}")
    from sklearn.metrics import roc_auc_score
    if 0 < ok.sum() < n: print(f"  AUROC of top probability for telling right from wrong: {roc_auc_score(ok, pm):.3f}")
    conf = {}
    for r in bad: conf[(r["gold"], r["pred"])] = conf.get((r["gold"], r["pred"]), 0) + 1
    print("  most common confusions (gold -> predicted):", sorted(conf.items(), key=lambda x: -x[1])[:5])
