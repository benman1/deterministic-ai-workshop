"""Probe 34 step 5: score the arms of PROTOCOL.md on the free-wording messages. Thresholds come from the probe 31 calibration split (not refit). Writes analysis.out."""
import json, math, random
import numpy as np
import sys; sys.path.insert(0, "../31_agent_step_cascade")
from flow import run_flow, reached
P31 = "../31_agent_step_cascade/"
CAL = json.load(open(P31 + "scenarios.json"))["cal"]; TEST = json.load(open("scenarios.json"))["test"]
H = {r["id"]: r for r in map(json.loads, open(P31 + "head_outputs.jsonl")) if r["split"] == "cal"}; H.update({r["id"]: r for r in map(json.loads, open("head_outputs.jsonl"))})
N = {r["id"]: r["nli_entail"] for r in map(json.loads, open(P31 + "nli.jsonl")) if r["split"] == "cal"}; N.update({r["id"]: r["nli_entail"] for r in map(json.loads, open("nli.jsonl"))})
L = {}
for j in map(json.loads, open("llm_answers.jsonl")): L[(j["id"], j["decision"])] = j
DEC = ("ref", "reason", "conflict"); rng = random.Random(0); out = []
def P(*a): s = " ".join(str(x) for x in a); print(s); out.append(s)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return ((c - h) / d, (c + h) / d)
def binom2(k, n):
    from math import comb
    k = min(k, n - k); return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
def llm(sc, d):
    if d == "ref" and not sc["two"]: return "first"
    j = L.get((sc["id"], d)); return j["answer"] if j and j["answer"] else None
def small(sc, d): return H[sc["id"]][d]["pred"] if (d != "ref" or sc["two"]) else "first"
def gold(sc): return sc["gold"]
def susp_conf(sc, d): return 1 - H[sc["id"]][d]["conf"]
def susp_nli(sc):
    e = N[sc["id"]]; return (1 - e) if H[sc["id"]]["reason"]["pred"] == "airline" else e
def thr(vals, rate): v = sorted(vals)[::-1]; return v[max(int(rate * len(v)) - 1, 0)]
cal_rows = {d: [sc for sc in CAL if d != "ref" or sc["two"]] for d in DEC}
T_CONF = {d: thr([susp_conf(sc, d) for sc in cal_rows[d]], 0.25) for d in DEC}
T_NLI = thr([susp_nli(sc) for sc in CAL], 0.12)
def esc_conf(sc, d): return susp_conf(sc, d) >= T_CONF[d]
def esc_both(sc, d): return esc_conf(sc, d) or (d == "reason" and susp_nli(sc) >= T_NLI)
def esc_ref(sc, d): return d == "ref" or esc_both(sc, d)   # POST HOC arm 6: added after the reference decision was seen to be the miss

def decisions(sc, who, escalate=None):
    dec, esc = {}, {}
    for d in DEC:
        e = bool(escalate and escalate(sc, d) and (d != "ref" or sc["two"]))
        a = llm(sc, d) if (who == "llm" or e) else (small(sc, d) if who == "small" else gold(sc)[d])
        dec[d] = a if a is not None else "INVALID"; esc[d] = e
    return dec, esc
def score(sc, dec): 
    try: return run_flow(sc, dec) == run_flow(sc, gold(sc))
    except Exception: return False
def calls(sc, dec, who, esc):
    asked = reached(sc, {k: (v if v != "INVALID" else "first") for k, v in dec.items()})
    return sum(1 for d in asked if who == "llm" or esc[d]), len(asked)

if any(llm(sc, d) is None and not (d == "ref" and not sc["two"]) for sc in TEST for d in DEC): P("WARNING: some large-model answers are missing or unparsed; they count as wrong")
ARMS = {"1 LLM only": ("llm", None), "2 small only": ("small", None), "3 cascade, confidence": ("small", esc_conf), "4 cascade, confidence + entailment": ("small", esc_both),
        "6 POST HOC: arm 4, always escalate the reference decision": ("small", esc_ref)}
res = {}
for name, (who, esc) in ARMS.items():
    ok, ncall, nread, escs = [], [], [], []
    for sc in TEST:
        dec, e = decisions(sc, who if who == "llm" else "small", esc)
        ok.append(score(sc, dec)); c, r = calls(sc, dec, who, e); ncall.append(c); nread.append(r); escs.append(e)
    res[name] = dict(ok=np.array(ok), calls=np.array(ncall), read=np.array(nread), esc=escs)
# random escalation at the per-decision rates of arm 4
rate4 = {d: np.mean([e[d] for sc, e in zip(TEST, res["4 cascade, confidence + entailment"]["esc"]) if d != "ref" or sc["two"]]) for d in DEC}
okr, cr = [], []
for _ in range(200):
    ok, cs = [], []
    for sc in TEST:
        e = {d: rng.random() < rate4[d] for d in DEC}; dec, _ = decisions(sc, "small", lambda s, d, e=e: e[d]); ok.append(score(sc, dec)); cs.append(calls(sc, dec, "small", e)[0])
    okr.append(np.mean(ok)); cr.append(np.mean(cs))
n = len(TEST); P(f"test scenarios {n}; per-decision escalation rates of arm 4 on test: " + ", ".join(f"{d} {rate4[d]:.3f}" for d in DEC))
P(f"thresholds (calibration): confidence suspicion {({d: round(T_CONF[d], 3) for d in DEC})}, entailment suspicion {T_NLI:.3f}")
llm_cost = np.mean([j["cost_usd"] for j in L.values() if j.get("cost_usd")]); llm_sec = float(np.median([j["seconds"] for j in L.values()]))
P(f"large model: {sorted(set(m for j in L.values() for m in (j.get('model') or [])))}; mean reported cost per call ${llm_cost:.6f}; median wall seconds per call (4 parallel) {llm_sec:.1f}; {len(L)} answers recorded, {sum(1 for j in L.values() if j['answer'] is None)} unparsed")
P("\nTable: task success, large-model calls and cost\n")
P(f"{'arm':38s} {'success':>8s} {'Wilson 95%':>17s} {'calls/1000 tasks':>17s} {'share of read decisions escalated':>34s} {'LLM $/1000 tasks':>17s}")
base = res["1 LLM only"]
for name, r in res.items():
    k = int(r["ok"].sum()); lo, hi = wilson(k, n); share = r["calls"].sum() / r["read"].sum()
    P(f"{name:38s} {k/n:8.3f} {lo:8.3f} to {hi:5.3f} {1000*r['calls'].mean():17.0f} {share:34.3f} {1000*r['calls'].mean()*llm_cost:17.2f}")
P(f"{'5 random escalation, arm 4 rates':38s} {np.mean(okr):8.3f} {'(mean of 200 draws)':>17s} {1000*np.mean(cr):17.0f}")
P("\nPaired comparison with arm 1 (LLM only): difference in success, exact McNemar, and 95% bootstrap interval clustered by reason phrasing\n")
clusters = {}
for i, sc in enumerate(TEST): clusters.setdefault(sc["phrase_ids"]["reason"], []).append(i)
keys = list(clusters)
def boot(a, b, B=2000):
    v = []
    for _ in range(B):
        idx = [i for k in rng.choices(keys, k=len(keys)) for i in clusters[k]]; v.append(a[idx].mean() - b[idx].mean())
    v.sort(); return v[int(0.025 * B)], v[int(0.975 * B) - 1]
for name, r in res.items():
    if name == "1 LLM only": continue
    only_b = int(((base["ok"]) & (~r["ok"])).sum()); only_r = int(((~base["ok"]) & (r["ok"])).sum()); lo, hi = boot(r["ok"], base["ok"])
    P(f"{name:38s} diff {r['ok'].mean()-base['ok'].mean():+.3f} (bootstrap {lo:+.3f} to {hi:+.3f}); only LLM-only right {only_b}, only this arm right {only_r}, exact p {binom2(only_b, only_b + only_r) if only_b + only_r else 1.0:.3f}")
# wrong small decisions and whether a trigger sent them to the large model
P("\nWrong small-model decisions (against gold) among decisions the plan reads, and how many each trigger escalated. 'Consequential' means the final outcome is wrong if only this decision is the small model's answer.\n")
for d in DEC:
    tot = wr = cons = e3 = e4 = c3 = c4 = 0
    for sc in TEST:
        if d == "ref" and not sc["two"]: continue
        asked = reached(sc, gold(sc))
        if d not in asked: continue
        tot += 1; a = small(sc, d)
        if a == gold(sc)[d]: continue
        wr += 1; dec = dict(gold(sc)); dec[d] = a; is_c = not score(sc, dec)
        cons += is_c; e3 += esc_conf(sc, d); e4 += esc_both(sc, d); c3 += is_c and esc_conf(sc, d); c4 += is_c and esc_both(sc, d)
    P(f"{d:9s} read {tot:4d}, small wrong {wr:3d} ({wr/tot:.3f}), consequential {cons:3d}; escalated by confidence {e3}/{wr} (consequential {c3}/{cons}), by confidence+entailment {e4}/{wr} (consequential {c4}/{cons})")
tc = tc3 = tc4 = 0
for d in DEC:
    for sc in TEST:
        if (d == "ref" and not sc["two"]) or d not in reached(sc, gold(sc)): continue
        a = small(sc, d)
        if a != gold(sc)[d]:
            dec = dict(gold(sc)); dec[d] = a
            if not score(sc, dec): tc += 1; tc3 += esc_conf(sc, d); tc4 += esc_both(sc, d)
tc6 = sum(1 for d in DEC for sc in TEST if not (d == "ref" and not sc["two"]) and d in reached(sc, gold(sc)) and small(sc, d) != gold(sc)[d] and not score(sc, {**gold(sc), d: small(sc, d)}) and esc_ref(sc, d))
P(f"arm 6 (post hoc): consequential wrong small decisions not escalated {tc - tc6} ({(tc - tc6) / tc:.3f})")
P(f"all decisions: consequential wrong small decisions {tc}; not escalated by arm 3 {tc-tc3} ({(tc-tc3)/tc:.3f}); not escalated by arm 4 {tc-tc4} ({(tc-tc4)/tc:.3f})")
a4 = res["4 cascade, confidence + entailment"]; a6 = res["6 POST HOC: arm 4, always escalate the reference decision"]; lo, hi = boot(a4["ok"], base["ok"])
kills = [("(a) success more than 3 points below LLM-only with the interval's upper end below 0", (a4["ok"].mean() - base["ok"].mean()) < -0.03 and hi < 0),
         ("(b) the large model handles more than 50% of read decisions", a4["calls"].sum() / a4["read"].sum() > 0.5),
         ("(c) more than 10% of consequential wrong small decisions not escalated", (tc - tc4) / tc > 0.10),
         ("(d) large-model calls per task above 60% of LLM-only", a4["calls"].mean() > 0.6 * base["calls"].mean())]
P("\nKill criteria of PROTOCOL.md for arm 4\n")
for t, v in kills: P(f"{t}: {'FIRED' if v else 'not fired'}")
lo6, hi6 = boot(a6["ok"], base["ok"])
kills6 = [("(a)", (a6["ok"].mean() - base["ok"].mean()) < -0.03 and hi6 < 0), ("(b)", a6["calls"].sum() / a6["read"].sum() > 0.5),
          ("(c)", (tc - tc6) / tc > 0.10), ("(d)", a6["calls"].mean() > 0.6 * base["calls"].mean())]
P("\nThe same four criteria for arm 6 (post hoc in the main run; the pre-registered target in confirm/)\n")
for t, v in kills6: P(f"{t}: {'FIRED' if v else 'not fired'}")
open("analysis.out", "w").write("\n".join(out) + "\n")
