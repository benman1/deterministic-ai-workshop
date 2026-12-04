"""Analysis of the claim-splitting run. Run from this directory: python analyze.py [scores.jsonl] > analysis.out
Answer-level task: flag an answer that holds an unsupported claim. Positive = an answer with one unsupported claim ("bad").
An answer's score is the minimum claim score; flagged when below 0.5 (the checker's own decision point, no tuning)."""
import json, math, random, sys, collections
import numpy as np

def binom_two_sided(k, n):
    """Exact two-sided p for k of n at p = 0.5 (doubled tail, capped at 1), the McNemar exact test."""
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


SC = sys.argv[1] if len(sys.argv) > 1 else "scores.jsonl"
A = {a["id"]: a for a in json.load(open("answers.json"))}
R = {r["id"]: r for r in map(json.loads, open(SC))}
ids = [i for i in A if i in R]
METHODS = ["whole", "rule", "llm", "gold"]
NAME = dict(whole="whole answer, one pass", rule="sentence split, one pass each", llm="Qwen3-1.7B claim list, one pass each", gold="true claims (oracle), one pass each")


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] < neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))  # lower score = more likely bad


def score(i, m): return min(R[i][m])
def flagged(i, m): return score(i, m) < 0.5
def correct(i, m): return flagged(i, m) == (A[i]["kind"] == "bad")


def table(sub, label):
    bad = [i for i in sub if A[i]["kind"] == "bad"]; clean = [i for i in sub if A[i]["kind"] == "clean"]
    print(f"\n== {label}: {len(bad)} answers with an unsupported claim, {len(clean)} fully supported ==")
    print(f"{'method':40s} {'caught':>20s} {'false flags':>20s} {'AUROC':>7s}")
    for m in METHODS:
        c = sum(flagged(i, m) for i in bad); f = sum(flagged(i, m) for i in clean)
        lo, hi = wilson(c, len(bad)); flo, fhi = wilson(f, len(clean))
        au = auroc([score(i, m) for i in bad], [score(i, m) for i in clean])
        print(f"{NAME[m]:40s} {c:3d}/{len(bad)} {c / len(bad):.3f} ({lo:.2f}-{hi:.2f}) {f:3d}/{len(clean)} {f / len(clean):.3f} ({flo:.2f}-{fhi:.2f}) {au:7.3f}")


def mcnemar(sub, m1, m2):
    n10 = sum(correct(i, m1) and not correct(i, m2) for i in sub); n01 = sum(correct(i, m2) and not correct(i, m1) for i in sub)
    p = 1.0 if n10 + n01 == 0 else binom_two_sided(min(n10, n01), n10 + n01)
    return n10, n01, p


print(f"{len(ids)} answers scored of {len(A)}")
table(ids, "all rounds (claims reused across rounds, so intervals are too narrow)")
r1 = [i for i in ids if A[i]["round"] == 1]
table(r1, "round 1 only (no claim reused; the conservative table)")

print("\n== exact McNemar on answer-level correctness (all rounds; Bonferroni threshold for 3 main comparisons 0.0167) ==")
for m1, m2 in (("whole", "rule"), ("whole", "llm"), ("rule", "llm"), ("whole", "gold"), ("rule", "gold")):
    n10, n01, p = mcnemar(ids, m1, m2); n10b, n01b, pb = mcnemar(r1, m1, m2)
    print(f"{m1:>5s} vs {m2:<5s}: only {m1} right {n10:3d}, only {m2} right {n01:3d}, p = {p:.4f} | round 1: {n10b}, {n01b}, p = {pb:.4f}")

# cluster bootstrap by group (round, group) for the AUROC difference
groups = collections.defaultdict(list)
for i in ids: groups[(A[i]["round"], A[i]["group"])].append(i)
keys = list(groups); rng = random.Random(0)
def au_m(sub, m):
    b = [score(i, m) for i in sub if A[i]["kind"] == "bad"]; c = [score(i, m) for i in sub if A[i]["kind"] == "clean"]
    return auroc(b, c)
print("\n== AUROC with a bootstrap over groups of claims (1,000 resamples), and differences ==")
boots = {m: [] for m in METHODS}; diffs = {k: [] for k in ("rule-whole", "llm-whole", "llm-rule", "gold-whole")}
for _ in range(1000):
    sub = [i for k in rng.choices(keys, k=len(keys)) for i in groups[k]]
    v = {m: au_m(sub, m) for m in METHODS}
    for m in METHODS: boots[m].append(v[m])
    diffs["rule-whole"].append(v["rule"] - v["whole"]); diffs["llm-whole"].append(v["llm"] - v["whole"]); diffs["llm-rule"].append(v["llm"] - v["rule"]); diffs["gold-whole"].append(v["gold"] - v["whole"])
for m in METHODS:
    print(f"{NAME[m]:40s} AUROC {au_m(ids, m):.3f} (95% {np.percentile(boots[m], 2.5):.3f} to {np.percentile(boots[m], 97.5):.3f})")
for k, v in diffs.items():
    print(f"difference {k:11s} {np.mean(v):+.3f} (95% {np.percentile(v, 2.5):+.3f} to {np.percentile(v, 97.5):+.3f})")

print("\n== where each method misses (bad answers caught, all rounds) ==")
for lab, sel in (("claim stale (contradicted by the old passage)", lambda a: a["bad_type"] == "stale"), ("claim absent from the context", lambda a: a["bad_type"] == "absent"),
                 ("bad claim in a joined (semicolon) sentence", lambda a: a["bad_in_merged"]), ("bad claim in its own sentence", lambda a: a["kind"] == "bad" and not a["bad_in_merged"]),
                 ("2 claims", lambda a: a["n_claims"] == 2 and a["kind"] == "bad"), ("3 claims", lambda a: a["n_claims"] == 3 and a["kind"] == "bad"), ("4 claims", lambda a: a["n_claims"] == 4 and a["kind"] == "bad")):
    sub = [i for i in ids if A[i]["kind"] == "bad" and sel(A[i])]
    print(f"{lab:46s} n={len(sub):3d} " + " | ".join(f"{m} {sum(flagged(i, m) for i in sub) / len(sub):.2f}" for m in METHODS))
clean = [i for i in ids if A[i]["kind"] == "clean"]
for lab, sub in (("clean answers with a joined sentence", [i for i in clean if A[i]["merged"]]), ("clean answers, all separate", [i for i in clean if not A[i]["merged"]])):
    print(f"{lab:46s} n={len(sub):3d} false flags " + " | ".join(f"{m} {sum(flagged(i, m) for i in sub) / len(sub):.2f}" for m in METHODS))

print("\n== how well each splitter splits ==")
for m, key in (("rule", "rule_claims"), ("llm", "llm_claims")):
    exact = sum(len(R[i][key]) == A[i]["n_claims"] for i in ids); under = sum(len(R[i][key]) < A[i]["n_claims"] for i in ids); over = sum(len(R[i][key]) > A[i]["n_claims"] for i in ids)
    print(f"{m}: right number of claims on {exact}/{len(ids)}, too few on {under}, too many on {over}")
print(f"llm: every number of the answer kept in the claim list on {sum(R[i]['numbers_kept_llm'] for i in ids)}/{len(ids)}")

print("\n== seconds per answer on 4 cores (median, 95th percentile) ==")
for m in METHODS:
    t = sorted(R[i][m + "_s"] for i in ids)
    print(f"{NAME[m]:40s} median {np.median(t):.2f} s, p95 {t[int(0.95 * len(t))]:.2f} s")
print(f"  of which the language model's generation: median {np.median([R[i]['llm_gen_s'] for i in ids]):.2f} s")

print("\n== false flags on fully supported answers, by number of claims (a flag needs only one claim below 0.5, so the rate compounds) ==")
for k in (2, 3, 4):
    sub = [i for i in ids if A[i]["kind"] == "clean" and A[i]["n_claims"] == k]
    if sub: print(f"{k} claims: n={len(sub):3d} " + " | ".join(f"{m} {sum(flagged(i, m) for i in sub) / len(sub):.2f}" for m in METHODS))
cl = [s for i in ids if A[i]["kind"] == "clean" for s in R[i]["gold"]]
print(f"single supported claims scored one by one against their answer's context: {sum(s < 0.5 for s in cl)}/{len(cl)} below 0.5 ({sum(s < 0.5 for s in cl) / len(cl):.3f}, Wilson {wilson(sum(s < 0.5 for s in cl), len(cl))[0]:.2f} to {wilson(sum(s < 0.5 for s in cl), len(cl))[1]:.2f})")

print("\n== catch rate at a matched false-flag rate (threshold = score that lets 90% of fully supported answers through; descriptive, same answers) ==")
for m in METHODS:
    cs = sorted(score(i, m) for i in ids if A[i]["kind"] == "clean"); thr = cs[int(0.10 * len(cs))]
    bad = [i for i in ids if A[i]["kind"] == "bad"]; c = sum(score(i, m) < thr for i in bad); lo, hi = wilson(c, len(bad))
    print(f"{NAME[m]:40s} threshold {thr:.3f}: catches {c}/{len(bad)} = {c / len(bad):.3f} (Wilson {lo:.2f} to {hi:.2f})")

late = [i for i in ids if A[i]["round"] >= 3]
if late:
    cal = [i for i in ids if A[i]["round"] <= 2]; print("\n== threshold set on rounds 1 and 2 (90% of supported answers pass), applied to rounds 3 and 4 (claims overlap across rounds; a descriptive check) ==")
    for m in METHODS:
        cs = sorted(score(i, m) for i in cal if A[i]["kind"] == "clean"); thr = cs[int(0.10 * len(cs))]
        bad = [i for i in late if A[i]["kind"] == "bad"]; good = [i for i in late if A[i]["kind"] == "clean"]
        c = sum(score(i, m) < thr for i in bad); f = sum(score(i, m) < thr for i in good); lo, hi = wilson(c, len(bad)); flo, fhi = wilson(f, len(good))
        print(f"{NAME[m]:40s} thr {thr:.3f}: catches {c}/{len(bad)} = {c / len(bad):.3f} ({lo:.2f}-{hi:.2f}); false flags {f}/{len(good)} = {f / len(good):.3f} ({flo:.2f}-{fhi:.2f})")

print("\n== each round alone (no claim reused inside a round): AUROC and exact McNemar of whole against each splitter ==")
for rnd in (1, 2, 3, 4):
    sub = [i for i in ids if A[i]["round"] == rnd]
    if not sub: continue
    a = {m: au_m(sub, m) for m in METHODS}
    mc = {m: mcnemar(sub, "whole", m) for m in ("rule", "llm", "gold")}
    print(f"round {rnd} ({len(sub)} answers): AUROC " + " | ".join(f"{m} {a[m]:.3f}" for m in METHODS) + " | McNemar whole vs " + ", ".join(f"{m}: {mc[m][0]}/{mc[m][1]} p={mc[m][2]:.3f}" for m in mc))
