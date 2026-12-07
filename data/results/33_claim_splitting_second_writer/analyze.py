"""Probe 33 step 4: AUROC by style. Run from this directory: python analyze.py > analysis.out
Positive = an answer with one unsupported claim; an answer's score is its minimum claim score; flagged below 0.5 (the checker's own cutoff)."""
import json, math, random, collections
import numpy as np
A = {a["id"]: a for a in json.load(open("answers_v2.json"))}; R = {r["id"]: r for r in map(json.loads, open("scores.jsonl"))}
ids = [i for i in A if i in R]; M = ["whole", "rule", "llm", "gold"]; rng = random.Random(0)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - h) / d, (c + h) / d
def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg); return float(((pos[:, None] < neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))
score = lambda i, m: min(R[i][m]); flagged = lambda i, m: score(i, m) < 0.5
def au(sub, m): return auroc([score(i, m) for i in sub if A[i]["kind"] == "bad"], [score(i, m) for i in sub if A[i]["kind"] == "clean"])
print(f"{len(ids)} answers scored of {len(A)}")
for st in ("all", "paraphrase", "pronoun", "implied"):
    sub = [i for i in ids if st == "all" or A[i]["style"] == st]; bad = [i for i in sub if A[i]["kind"] == "bad"]; clean = [i for i in sub if A[i]["kind"] == "clean"]
    groups = collections.defaultdict(list)
    for i in sub: groups[(A[i]["style"], A[i]["group"])].append(i)
    keys = list(groups); boots = {m: [] for m in M}; diff = {"rule-whole": [], "llm-whole": [], "llm-rule": [], "gold-whole": []}
    for _ in range(1000):
        s = [i for k in rng.choices(keys, k=len(keys)) for i in groups[k]]
        if not any(A[i]["kind"] == "bad" for i in s) or not any(A[i]["kind"] == "clean" for i in s): continue
        v = {m: au(s, m) for m in M}
        for m in M: boots[m].append(v[m])
        diff["rule-whole"].append(v["rule"] - v["whole"]); diff["llm-whole"].append(v["llm"] - v["whole"]); diff["llm-rule"].append(v["llm"] - v["rule"]); diff["gold-whole"].append(v["gold"] - v["whole"])
    print(f"\n== {st}: {len(bad)} bad, {len(clean)} supported answers, {len(keys)} group-styles ==")
    print(f"{'method':6s} {'bad caught at 0.5':>22s} {'supported flagged':>24s} {'AUROC (bootstrap over groups)':>34s}")
    for m in M:
        c = sum(flagged(i, m) for i in bad); f = sum(flagged(i, m) for i in clean); lo, hi = wilson(c, len(bad)); flo, fhi = wilson(f, len(clean))
        print(f"{m:6s} {c:3d}/{len(bad)} {c/len(bad):.3f} ({lo:.2f}-{hi:.2f}) {f:3d}/{len(clean)} {f/len(clean):.3f} ({flo:.2f}-{fhi:.2f})   {au(sub, m):.3f} ({np.percentile(boots[m], 2.5):.3f} to {np.percentile(boots[m], 97.5):.3f})")
    for k, v in diff.items(): print(f"difference {k:10s} {np.mean(v):+.3f} (95% {np.percentile(v, 2.5):+.3f} to {np.percentile(v, 97.5):+.3f})")
    for key, nm in (("rule_claims", "rule"), ("llm_claims", "llm")):
        print(f"{nm}: right number of claims on {sum(len(R[i][key]) == A[i]['n_claims'] for i in sub)}/{len(sub)}, too few {sum(len(R[i][key]) < A[i]['n_claims'] for i in sub)}, too many {sum(len(R[i][key]) > A[i]['n_claims'] for i in sub)}")
