"""Probe 32 step 4: does MiniCheck added to the cross-encoder score separate bad answers from good ones? Run: python analyze.py > analysis.out
Positive = bad answer. Rows = non-refusal answers (refusals are released by a rule and not scored). Combined = logistic regression on logit(mc) and logit(ce),
out-of-fold over 5 stratified folds (repeated with 20 seeds, the mean of the out-of-fold scores is used)."""
import json, math, random
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
Q = {q["id"]: q for q in json.load(open("questions.json"))}; L = {l["id"]: l for l in map(json.loads, open("labels.jsonl"))}; MC = {m["id"]: m["mc"] for m in map(json.loads, open("mc.jsonl"))}
FLIP = {"e14", "e11", "e08", "x001"}   # four judged-bad answers the author reads as acceptable (sensitivity analysis only; the primary labels are the judge's)
def table(flip):
    ids = [i for i in L if L[i]["label"] in ("good", "bad")]
    y = np.array([(L[i]["label"] == "bad") and not (flip and i in FLIP) for i in ids], dtype=int)
    mc = np.array([MC[i] for i in ids]); ce = np.array([Q[i]["rel_top"] for i in ids]); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    X = np.c_[lg(mc), lg(ce)]; oof = np.zeros(len(y))
    for seed in range(20):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            oof[te] += LogisticRegression(C=1.0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] / 20
    return ids, y, {"mc": -mc, "ce": -ce, "combined": oof}
def auroc(pos, neg): return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - h) / d, (c + h) / d
for flip in (False, True):
    ids, y, S = table(flip); n = len(y); rng = random.Random(0)
    print(f"\n===== {'SENSITIVITY: four judged-bad answers read as acceptable' if flip else 'PRIMARY labels (judge for answerable, construction for unanswerable)'}: {n} scored answers, {y.sum()} bad, {n - y.sum()} good =====")
    boots = {k: [] for k in S}; dif = {"combined-mc": [], "combined-ce": [], "mc-ce": []}
    for _ in range(1000):
        idx = np.array([rng.randrange(n) for _ in range(n)])
        if y[idx].sum() in (0, len(idx)): continue
        a = {k: auroc(v[idx][y[idx] == 1], v[idx][y[idx] == 0]) for k, v in S.items()}
        for k in S: boots[k].append(a[k])
        dif["combined-mc"].append(a["combined"] - a["mc"]); dif["combined-ce"].append(a["combined"] - a["ce"]); dif["mc-ce"].append(a["mc"] - a["ce"])
    for k, v in S.items(): print(f"AUROC {k:9s} {auroc(v[y == 1], v[y == 0]):.3f} (95% bootstrap over answers {np.percentile(boots[k], 2.5):.3f} to {np.percentile(boots[k], 97.5):.3f})")
    for k, v in dif.items(): print(f"difference {k:12s} {np.mean(v):+.3f} (95% {np.percentile(v, 2.5):+.3f} to {np.percentile(v, 97.5):+.3f})  {'interval excludes zero' if np.percentile(v, 2.5) > 0 or np.percentile(v, 97.5) < 0 else 'interval includes zero'}")
    print("bad answers caught when 90% of good answers pass (threshold on the score):")
    for k, v in S.items():
        good = np.sort(v[y == 0]); thr = good[int(math.ceil(0.9 * len(good))) - 1]; c = int((v[y == 1] > thr).sum()); lo, hi = wilson(c, int(y.sum())); print(f"   {k:9s} {c}/{int(y.sum())} = {c / y.sum():.3f} (Wilson {lo:.2f} to {hi:.2f})")
    for nm, sel in (("answerable questions (judge labels)", [Q[i]["kind"] in ("answerable", "eval_answerable") for i in ids]), ("unanswerable questions (bad by construction)", [Q[i]["kind"].endswith("unanswerable") for i in ids])):
        sel = np.array(sel); print(f"   {nm}: n {sel.sum()}, bad {int(y[sel].sum())}; mean mc {np.mean([-S['mc'][j] for j in np.where(sel)[0]]):.3f}")
ids, y, S = table(False)
print("\nrefusals released by the rule:", sum(1 for l in L.values() if l["label"] == "refusal"), "of", len(L), "answers; refusals on answerable questions:", sum(1 for i, l in L.items() if l["label"] == "refusal" and Q[i]["kind"] in ("answerable", "eval_answerable")))
print("share of bad answers whose top passage was not a gold document:", f"{np.mean([not (Q[i]['top'] in (Q[i]['gold'] or [])) for i, yy in zip(ids, y) if yy and Q[i]['gold']]):.3f}", "(answerable bad answers only)")
