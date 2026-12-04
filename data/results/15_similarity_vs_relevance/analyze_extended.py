"""Analysis of scores_extended.jsonl for notebook 15 (extended question set).
Run from the repo root: python data/results/15_similarity_vs_relevance/analyze_extended.py
Prints the tables and writes analysis_extended.json."""
import json, math
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

DIR = Path("data/results/15_similarity_vs_relevance")
R = [json.loads(l) for l in open(DIR / "scores_extended.jsonl")]
QX = {q["id"]: q for q in json.load(open("data/rag/meridian/questions_extended.json"))}
for r in R:                                   # gold labels come from the question file, so a corrected label needs no rescoring
    if r["id"] in QX and "gold_doc_ids" in QX[r["id"]]: r["gold_doc_ids"] = QX[r["id"]]["gold_doc_ids"]
meta = {}
for p in sorted(Path("data/rag/meridian").glob("*/*.md")):
    head = p.read_text().split("---\n", 2)[1]; m = dict(l.split(": ", 1) for l in head.strip().splitlines() if ": " in l)
    meta[m["doc_id"]] = m
bad = {d for d, m in meta.items() if m["is_current"] != "true" or m["audience"] != "customer"}
ANS = [r for r in R if r["kind"] in ("eval_answerable", "answerable")]
NEG_KINDS = ["same_topic_unanswerable", "other_place_unanswerable", "generic_unanswerable", "original_unanswerable"]
NEG = [r for r in R if r["kind"] in NEG_KINDS]
AGENT = [r for r in R if r["kind"] == "agent_only"]
wilson = lambda k, n, z=1.96: ((lambda p, d: ((p + z*z/2/n)/d - z*math.sqrt(p*(1-p)/n + z*z/4/n/n)/d, (p + z*z/2/n)/d + z*math.sqrt(p*(1-p)/n + z*z/4/n/n)/d))(k/n, 1 + z*z/n)) if n else (float("nan"),) * 2
out = {"n_answerable": len(ANS), "n_unanswerable": len(NEG), "n_agent_only": len(AGENT), "kinds": {k: sum(r["kind"] == k for r in R) for k in sorted({r["kind"] for r in R})}}
counts = ", ".join("%s %d" % (k.split("_")[0], sum(r["kind"] == k for r in NEG)) for k in NEG_KINDS)
print(f"answerable {len(ANS)}, unanswerable {len(NEG)} ({counts}), agent-only {len(AGENT)}")

# 1. which ranker puts a gold document first
print("\n1. Ranker, top-1 right and a superseded or agent-only document in the top 3")
ok = {}
for s in ("bm25", "dense", "fused", "rerank"):
    ok[s] = np.array([r[s][0] in r["gold_doc_ids"] for r in ANS]); k = int(ok[s].sum()); lo, hi = wilson(k, len(ANS))
    b3 = sum(bool(set(r[s][:3]) & bad) for r in ANS)
    out[f"top1_{s}"] = dict(k=k, n=len(ANS), wilson=[lo, hi], bad_top3=b3)
    print(f"   {s:7s} {k}/{len(ANS)} = {k/len(ANS):.3f} [{lo:.3f}, {hi:.3f}]   bad in top 3: {b3} ({b3/len(ANS):.0%})")
def mcn(a, b):
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum()); return n10, n01, (binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0)
for a, b in (("rerank", "dense"), ("fused", "dense"), ("rerank", "fused")):
    n10, n01, p = mcn(ok[a], ok[b]); out[f"mcnemar_{a}_vs_{b}"] = dict(only_a=n10, only_b=n01, p=p)
    print(f"   {a} vs {b}: only {a} right {n10}, only {b} right {n01}, exact McNemar p = {p:.3f}")
trap = [r for r in ANS if r.get("query_type") == "stale_trap"]
print(f"   stale traps (n={len(trap)}): dense first doc superseded in {sum(r['dense'][0] in bad for r in trap)}, rerank in {sum(r['rerank'][0] in bad for r in trap)}")

# 2. gate: does the best-document score separate answerable from unanswerable
def auroc_ci(neg, pos, B=2000, seed=0):
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]; a = roc_auc_score(y, np.r_[neg, pos]); rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        i, j = rng.integers(0, len(neg), len(neg)), rng.integers(0, len(pos), len(pos))
        bs.append(roc_auc_score(np.r_[np.zeros(len(i)), np.ones(len(j))], np.r_[neg[i], pos[j]]))
    return a, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
print("\n2. Gate: AUROC of the best document's score, answerable against each kind of unanswerable (95% bootstrap over questions)")
SC = {"cosine": "cos_top", "cross-encoder": "rel_top"}
out["auroc"] = {}
for name, key in SC.items():
    pos = np.array([r[key] for r in ANS])
    for label, sel in (("all unanswerable", NEG), *((k, [r for r in NEG if r["kind"] == k]) for k in NEG_KINDS[:3])):
        neg = np.array([r[key] for r in sel]); a, lo, hi = auroc_ci(neg, pos)
        out["auroc"][f"{name}|{label}"] = dict(auroc=a, ci=[lo, hi], n_neg=len(sel), neg_median=float(np.median(neg)), pos_median=float(np.median(pos)))
        print(f"   {name:14s} vs {label:25s} (n={len(sel):3d}) AUROC {a:.3f} [{lo:.3f}, {hi:.3f}]   median score answerable {np.median(pos):.3f}, unanswerable {np.median(neg):.3f}")

# 3. threshold fixed on the calibration half, tested on the test half
print("\n3. Threshold: the 5th percentile of calibration-half answerable scores (so 95% of answerable questions pass), applied to the test half")
out["threshold"] = {}
for name, key in SC.items():
    cal = np.array([r[key] for r in ANS if r["split"] == "calibration"]); t = float(np.quantile(cal, 0.05))
    te_a = np.array([r[key] for r in ANS if r["split"] == "test"]); pa = int((te_a >= t).sum())
    row = dict(threshold=t, answerable_pass=[pa, len(te_a)], answerable_pass_wilson=list(wilson(pa, len(te_a))), by_kind={})
    print(f"   {name}: threshold {t:.3f}; test answerable passing {pa}/{len(te_a)} = {pa/len(te_a):.3f} {tuple(round(x,3) for x in wilson(pa, len(te_a)))}")
    tot_k = tot_n = 0
    for k in NEG_KINDS[:3]:
        s = np.array([r[key] for r in NEG if r["kind"] == k and r["split"] == "test"]); fa = int((s >= t).sum()); tot_k += fa; tot_n += len(s)
        row["by_kind"][k] = dict(false_accept=[fa, len(s)], wilson=list(wilson(fa, len(s))))
        print(f"      unanswerable, {k:25s} wrongly passed {fa}/{len(s)} = {fa/len(s):.3f} {tuple(round(x,3) for x in wilson(fa, len(s)))}")
    row["all_unanswerable_false_accept"] = dict(k=tot_k, n=tot_n, wilson=list(wilson(tot_k, tot_n)))
    print(f"      all unanswerable           wrongly passed {tot_k}/{tot_n} = {tot_k/tot_n:.3f} {tuple(round(x,3) for x in wilson(tot_k, tot_n))}")
    ag = np.array([r[key] for r in AGENT if r["split"] == "test"]); row["agent_only_pass"] = [int((ag >= t).sum()), len(ag)]
    print(f"      agent-only questions passing the threshold (test half): {row['agent_only_pass'][0]}/{row['agent_only_pass'][1]}")
    out["threshold"][name] = row
# threshold on the stricter side: reject all unanswerable same-topic in calibration, what is lost
print("\n4. Same-topic questions: highest calibration unanswerable score against the answerable scores")
for name, key in SC.items():
    cu = max(r[key] for r in NEG if r["split"] == "calibration"); pos = np.array([r[key] for r in ANS if r["split"] == "test"])
    share = float((pos >= cu).mean()); out["threshold"][name]["strict_threshold"] = dict(value=cu, answerable_test_pass=share)
    print(f"   {name}: a threshold above every calibration unanswerable score ({cu:.3f}) passes {share:.1%} of test answerable questions")
(DIR / "analysis_extended.json").write_text(json.dumps(out, indent=1, default=float))
