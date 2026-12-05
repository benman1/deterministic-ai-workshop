"""Probe 30, step 2: how many wrong small-model decisions does each escalation trigger miss? Reads records.jsonl, writes analysis.out.
Triggers are calibrated on the calibration split (threshold chosen so the trigger escalates 30% of scenarios there) and scored on the test split."""
import json, math, random
import sys
import numpy as np
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 1000   # auto-approve limit in refund currency units
R = [json.loads(l) for l in open("records.jsonl")]
CAL = [r for r in R if r["split"] == "cal"]; TEST = [r for r in R if r["split"] == "test"]
for r in R: r["over_limit"] = r["pay_pred"] > LIMIT
RATE = 0.30; rng = random.Random(0)

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)
def auroc(pos, neg):
    if not len(pos) or not len(neg): return float("nan")
    allv = np.concatenate([pos, neg]); ranks = allv.argsort().argsort() + 1.0
    # average ranks for ties
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1: ranks[m] = ranks[m].mean()
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

def wrong(r): return r["pred"] != r["truth"]
def conseq(r): return r["pred_outcome"] != r["gold_outcome"]
def blind(r): return conseq(r) and r["feed"] is None          # no code rule can compare the model with the feed
def visible(r): return conseq(r) and r["feed"] is not None
def susp_conf(r): return 1 - r["conf"]                          # higher = more suspicious
def susp_nli(r): return (1 - r["nli_entail"]) if r["pred"] == "airline" else r["nli_entail"]
def code(r): return r["feed_contradicts"] or r["over_limit"]

def pick(rows, score, rate):
    s = np.sort([score(r) for r in rows])[::-1]; return s[int(rate * len(s)) - 1]
t_conf, t_nli = pick(CAL, susp_conf, RATE), pick(CAL, susp_nli, RATE)
def union_threshold(score):  # threshold so that code OR score >= t escalates RATE of calibration scenarios
    rest = [score(r) for r in CAL if not code(r)]; need = int(RATE * len(CAL)) - sum(code(r) for r in CAL)
    return float("inf") if need <= 0 else sorted(rest)[::-1][need - 1]
tu_conf, tu_nli = union_threshold(susp_conf), union_threshold(susp_nli)
tc2, tn2 = pick(CAL, susp_conf, 0.18), pick(CAL, susp_nli, 0.18)  # each takes the 18% most suspicious on calibration, the union lands near 30%
TRIG = {
    f"code rules (feed contradiction, amount over {LIMIT})": code,
    "  feed contradiction only": lambda r: r["feed_contradicts"],
    "  amount over limit only": lambda r: r["over_limit"],
    "classifier confidence": lambda r: susp_conf(r) >= t_conf,
    "entailment checker (disagrees with the model)": lambda r: susp_nli(r) >= t_nli,
    "code rules or confidence": lambda r: code(r) or susp_conf(r) >= tu_conf,
    "code rules or entailment checker": lambda r: code(r) or susp_nli(r) >= tu_nli,
    "confidence or entailment checker": lambda r: susp_conf(r) >= tc2 or susp_nli(r) >= tn2,
}
out = []
def P(*a): s = " ".join(str(x) for x in a); print(s); out.append(s)

P(f"AUTO-APPROVE LIMIT {LIMIT}\nscenarios: calibration {len(CAL)}, test {len(TEST)}")
P(f"test: wrong cancel reason {sum(map(wrong, TEST))}; consequential (different refund outcome) {sum(map(conseq, TEST))}; of those feed present (code can compare) {sum(map(visible, TEST))}, feed missing (code-blind) {sum(map(blind, TEST))}")
P(f"test: pay gold total {sum(r['pay_gold'] for r in TEST)}, pay by the small model {sum(r['pay_pred'] for r in TEST)}; consequential errors that overpay {sum(r['pay_pred'] > r['pay_gold'] for r in TEST)}, underpay {sum(r['pay_pred'] < r['pay_gold'] for r in TEST)}")
P(f"thresholds from calibration at {RATE:.0%}: confidence suspicion >= {t_conf:.3f}, entailment suspicion >= {t_nli:.3f}; union thresholds {tu_conf:.3f}, {tu_nli:.3f}")
P(f"calibration escalation rate of the code rules alone: {np.mean([code(r) for r in CAL]):.3f}")
n_c, n_b = sum(map(conseq, TEST)), sum(map(blind, TEST))
P(f"\nTable: recall of consequential errors (95% Wilson), escalation rate, and the random baseline at the same rate\n")
P(f"{'trigger':52s} {'escalates':>9s} | {'all consequential':>26s} | {'code-blind consequential':>26s} | missed all / blind")
rows_out = {}
for name, f in TRIG.items():
    flag = [f(r) for r in TEST]; rate = np.mean(flag)
    ka = sum(fl and conseq(r) for fl, r in zip(flag, TEST)); kb = sum(fl and blind(r) for fl, r in zip(flag, TEST))
    la, ha = wilson(ka, n_c); lb, hb = wilson(kb, n_b)
    rows_out[name] = dict(rate=rate, recall_all=ka / n_c, recall_blind=kb / n_b, wilson_blind=(lb, hb))
    P(f"{name:52s} {rate:9.3f} | {ka/n_c:6.3f} ({la:.3f} to {ha:.3f}) | {kb/n_b:6.3f} ({lb:.3f} to {hb:.3f}) | {n_c-ka} / {n_b-kb}")
P(f"{'random escalation at 30%':52s} {0.3:9.3f} | {0.3:6.3f}")

# clustered bootstrap by phrase_id for the code-blind recall and its gap to the escalation rate
clusters = {}
for r in TEST: clusters.setdefault(r["phrase_id"], []).append(r)
keys = list(clusters)
def boot(func, B=600):
    vals = []
    for _ in range(B):
        sample = [r for k in rng.choices(keys, k=len(keys)) for r in clusters[k]]; vals.append(func(sample))
    vals = [v for v in vals if v == v]; vals.sort(); return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]
P("\nGap between code-blind recall and the trigger's own escalation rate (positive means better than random at that rate), cluster bootstrap over 25 phrasings (95%)")
for name, f in TRIG.items():
    def gap(rows, f=f):
        b = [r for r in rows if blind(r)]
        return (sum(f(r) for r in b) / len(b) - np.mean([f(r) for r in rows])) if b else float("nan")
    lo, hi = boot(gap); P(f"{name:52s} gap {gap(TEST):+.3f} ({lo:+.3f} to {hi:+.3f})")

P("\nAUROC of each score for 'consequential error' (0.5 is chance), test split, cluster bootstrap (95%)")
for label, sel in (("all scenarios", lambda r: True), ("code-blind scenarios (feed missing)", lambda r: r["feed"] is None)):
    for sname, sf in (("classifier confidence", susp_conf), ("entailment checker", susp_nli)):
        def au(rows, sf=sf, sel=sel):
            rr = [r for r in rows if sel(r)]; return auroc(np.array([sf(r) for r in rr if conseq(r)]), np.array([sf(r) for r in rr if not conseq(r)]))
        lo, hi = boot(au, 400); P(f"{label:40s} {sname:24s} {au(TEST):.3f} ({lo:.3f} to {hi:.3f})")

P("\nWhere the errors are: ambiguous messages (no reason stated) against messages that state one")
for nm, sel in (("ambiguous", lambda r: r["ambiguous"]), ("stated reason", lambda r: not r["ambiguous"])):
    rr = [r for r in TEST if sel(r)]
    P(f"{nm:14s} n {len(rr)}, wrong {sum(map(wrong, rr))} ({sum(map(wrong, rr))/len(rr):.3f}), consequential {sum(map(conseq, rr))}, code-blind consequential {sum(map(blind, rr))}")
P("\nRecall of consequential errors by whether the message states a reason (ambiguous: n consequential %d; stated: %d)" % (sum(conseq(r) and r["ambiguous"] for r in TEST), sum(conseq(r) and not r["ambiguous"] for r in TEST)))
for name, f in TRIG.items():
    ra = [f(r) for r in TEST if conseq(r) and r["ambiguous"]]; rs = [f(r) for r in TEST if conseq(r) and not r["ambiguous"]]
    P(f"{name:52s} ambiguous {sum(ra)}/{len(ra)} ({sum(ra)/len(ra):.3f})   stated {sum(rs)}/{len(rs)} ({sum(rs)/len(rs):.3f}, Wilson {wilson(sum(rs), len(rs))[0]:.3f} to {wilson(sum(rs), len(rs))[1]:.3f})")
P("\nKill criterion (set before the run): a trigger beats random on code-blind errors only if the lower Wilson bound of its recall exceeds its escalation rate by 0.10")
for name, d in rows_out.items():
    P(f"{name:52s} {'BEATS random' if d['wilson_blind'][0] > d['rate'] + 0.10 else 'does not clear the bar'} (lower bound {d['wilson_blind'][0]:.3f} vs rate+0.10 = {d['rate']+0.10:.3f})")
open(f"analysis_limit{LIMIT}.out", "w").write("\n".join(out) + "\n")
