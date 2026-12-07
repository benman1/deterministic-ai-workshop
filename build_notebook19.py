"""Build and run 19_checking_claims_and_escalating.ipynb: the three probes of 4 to 5 December 2026 (29 claim splitting, 30 trigger audit, 31 agent-step cascade).
Every code cell recomputes its numbers from the recorded files under data/results/ (no model is called), and the last cell of each section checks the result against
the analysis.out the probe wrote. Run from the repo root: .venv/bin/python build_notebook19.py"""
from pathlib import Path
import nbformat
from nbclient import NotebookClient

MD, CODE = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
nb = nbformat.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
C = nb.cells

C.append(MD("""# 19 Checking claims one by one, and deciding which decisions go to the large model

Three questions about the middle of a system that puts a small model in front of a large one. Each section reads a recorded run (`data/results/29_claim_splitting`, `30_trigger_audit`, `31_agent_step_cascade`), recomputes the numbers in the cells below, and checks them against the `analysis.out` the run wrote. No model is called here: the checker scores, the small-model outputs and the large model's answers were recorded once, so the notebook runs in under two minutes on a laptop CPU.

1. **Claim splitting.** An answer holds two to four claims and one of them may be unsupported. Does checking each claim beat checking the whole answer?
2. **Escalation triggers.** A small model decides a refund reason from a customer message and some of its errors change the refund. Which signal sends those errors to a large model: code rules, the classifier's own confidence, or a separate entailment checker?
3. **A cascade inside a fixed plan.** A refund flow with its plan fixed in code reads three things from the message. How does task success compare for the large model alone, small models alone and small models that escalate on a trigger, and how many large-model calls does each use?

**What these runs are.** All messages and answers are synthetic and written by one author from phrase banks, so real wording will cost the small models more accuracy than shown. The pre-set criteria are in each probe's README or `PROTOCOL.md`. Where a rule was added after seeing a result, the section says so."""))

C.append(CODE("""import json, math, random, collections
from pathlib import Path
import numpy as np
RES = Path("data/results")
def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return ((c - h) / d, (c + h) / d)
def binom2(k, n):
    # exact two-sided p for k of n at p = 0.5 (doubled tail, capped at 1): the exact McNemar test
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)
def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)   # counts ties as half; used with the convention stated in each section
    return float(((pos[:, None] < neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))
def recorded(path, *needles):
    # check that every number we print also appears in the analysis the probe wrote
    text = Path(path).read_text(); missing = [n for n in needles if n not in text]
    print("matches the recorded analysis" if not missing else f"NOT FOUND in {path}: {missing}")
    assert not missing"""))

# ---------------------------------------------------------------- section 1
C.append(MD("""## 1. Claim splitting (probe 29)

**The setup.** 312 answers built from 118 Meridian claim pairs: half hold one unsupported claim (an old policy value, or a claim the passage never makes), half hold only supported claims, with two, three or four claims each. One checker (MiniCheck-RoBERTa-Large, MIT licence) scores a claim against its passage. An answer's score is its lowest claim score, and an answer is flagged when that score is below the checker's own 0.5. Four ways to cut the answer into claims:

- `whole`: the whole answer as one claim, one pass.
- `rule`: split on sentence-ending punctuation, one pass per sentence.
- `llm`: Qwen3-1.7B lists the claims, one pass per claim.
- `gold`: the true claims, one pass each. This is what a perfect splitter would give.

The positive class is the answer with an unsupported claim, and a lower score means more likely bad, so AUROC below is the chance that a random bad answer scores lower than a random supported one."""))

C.append(CODE("""D29 = RES / "29_claim_splitting"
A = {a["id"]: a for a in json.load(open(D29 / "answers.json"))}
S = {r["id"]: r for r in map(json.loads, open(D29 / "scores.jsonl"))}
ids = [i for i in A if i in S]; METHODS = ["whole", "rule", "llm", "gold"]
score = lambda i, m: min(S[i][m]); flagged = lambda i, m: score(i, m) < 0.5
def table(sub, label):
    bad = [i for i in sub if A[i]["kind"] == "bad"]; clean = [i for i in sub if A[i]["kind"] == "clean"]
    print(f"{label}: {len(bad)} answers with an unsupported claim, {len(clean)} fully supported")
    print(f"{'method':8s} {'bad caught at 0.5':>26s} {'supported answers flagged':>30s} {'AUROC':>7s}")
    for m in METHODS:
        c = sum(flagged(i, m) for i in bad); f = sum(flagged(i, m) for i in clean); lo, hi = wilson(c, len(bad)); flo, fhi = wilson(f, len(clean))
        print(f"{m:8s} {c:3d}/{len(bad)} {c/len(bad):.3f} ({lo:.2f}-{hi:.2f}) {f:3d}/{len(clean)} {f/len(clean):.3f} ({flo:.2f}-{fhi:.2f}) {auroc([score(i, m) for i in bad], [score(i, m) for i in clean]):7.3f}")
    print()
table(ids, "all four rounds (claims are reused across rounds, so these intervals are too narrow)")
table([i for i in ids if A[i]["round"] == 1], "round 1 only (no claim reused: the conservative table)")"""))

C.append(MD("""Every method catches almost every bad answer at 0.5, so the catch rate hides the difference. The cost sits in the second column: a supported answer is flagged when any one of its claims scores below 0.5, and the checker scores about one supported claim in six below 0.5. The next cell measures the AUROC difference with a bootstrap that resamples groups of claims, and counts how often the rule split gets the claim count right."""))

C.append(CODE("""groups = collections.defaultdict(list)
for i in ids: groups[(A[i]["round"], A[i]["group"])].append(i)
keys = list(groups); rng = random.Random(0)
def au(sub, m): return auroc([score(i, m) for i in sub if A[i]["kind"] == "bad"], [score(i, m) for i in sub if A[i]["kind"] == "clean"])
diffs = {k: [] for k in ("rule-whole", "llm-whole", "llm-rule")}; boots = {m: [] for m in METHODS}
for _ in range(1000):
    sub = [i for k in rng.choices(keys, k=len(keys)) for i in groups[k]]; v = {m: au(sub, m) for m in METHODS}
    for m in METHODS: boots[m].append(v[m])
    diffs["rule-whole"].append(v["rule"] - v["whole"]); diffs["llm-whole"].append(v["llm"] - v["whole"]); diffs["llm-rule"].append(v["llm"] - v["rule"])
for m in METHODS: print(f"{m:6s} AUROC {au(ids, m):.3f} (95% {np.percentile(boots[m], 2.5):.3f} to {np.percentile(boots[m], 97.5):.3f})")
for k, v in diffs.items(): print(f"difference {k:11s} {np.mean(v):+.3f} (95% {np.percentile(v, 2.5):+.3f} to {np.percentile(v, 97.5):+.3f})")
for key, name in (("rule_claims", "rule"), ("llm_claims", "llm")):
    print(f"{name}: right number of claims on {sum(len(S[i][key]) == A[i]['n_claims'] for i in ids)}/{len(ids)}, too few on {sum(len(S[i][key]) < A[i]['n_claims'] for i in ids)}, too many on {sum(len(S[i][key]) > A[i]['n_claims'] for i in ids)}")
print("seconds per answer (median):", {m: round(float(np.median([S[i][m + '_s'] for i in ids])), 2) for m in METHODS})
print("threshold that lets 90% of supported answers through, then the share of bad answers caught (descriptive, same answers):")
for m in METHODS:
    cs = sorted(score(i, m) for i in ids if A[i]["kind"] == "clean"); thr = cs[int(0.10 * len(cs))]; bad = [i for i in ids if A[i]["kind"] == "bad"]
    c = sum(score(i, m) < thr for i in bad); lo, hi = wilson(c, len(bad)); print(f"   {m:6s} threshold {thr:.3f}: {c}/{len(bad)} = {c/len(bad):.3f} (Wilson {lo:.2f} to {hi:.2f})")"""))

C.append(CODE("""recorded(D29 / "analysis.out", "0.873 (95% 0.834 to 0.909)", "0.946 (95% 0.924 to 0.966)", "0.949 (95% 0.927 to 0.968)", "right number of claims on 254/312", "right number of claims on 152/312",
         "threshold", "130/156 = 0.833")
from IPython.display import Image
Image(filename=str(D29 / "claim_splitting.png"))"""))

C.append(MD("""**What section 1 says.** Splitting the answer into sentences raised AUROC from 0.873 to 0.946 (difference +0.073, bootstrap 0.045 to 0.104), and a language-model claim list gave 0.949, a tie with the sentence split (difference +0.003, -0.008 to +0.012) at about seven times the time per answer (8.15 s against 1.22 s on four cores). At a threshold that lets 90% of supported answers through, the language-model list catches 130 of 156 bad answers, the same as the true-claims oracle.

**Limits.** The claims were written by one author in templates (one fact per claim, no pronouns, no implied claims), one unsupported claim per bad answer. The sentence split missed the claim count on 160 of 312 answers (semicolon-joined claims) and still ranked as well as the language-model list, so a harder test would separate them. The checker's 0.5 cutoff flags 41% to 66% of supported answers, so the threshold needs calibrating on your own supported answers. A second writer for the claim wording, a test with pronouns and implied claims, and a checker built for long passages are not done."""))

# ---------------------------------------------------------------- section 2
C.append(MD("""## 2. Which signal should send a decision to the large model? (probe 30)

**The setup.** A small classifier (bge-small embeddings plus logistic regression) reads a customer message and decides who cancelled, `airline` or `customer`. Code applies the refund policy to that reason. Half of the bookings have an airline feed that code can compare with the model's reason; half have none, so a wrong reason there is invisible to every code rule. A **consequential error** is a wrong reason that changes the refund outcome. 6,000 test scenarios, 2,000 calibration scenarios, 25 reason phrasings.

Four triggers, each calibrated on the calibration split to escalate 30% of scenarios: code rules (the feed contradicts the model, or the refund is above an auto-approve limit), the classifier's own confidence, a separate entailment checker (cross-encoder/nli-deberta-v3-base, scoring how strongly the message entails "the airline cancelled"), and the combinations. A random trigger at the same rate is the baseline.

**A change made after seeing the data.** The first auto-approve limit, 1,000, escalated 64% of all scenarios by itself, so code rules would have escalated more than any 30% budget. I added 2,500 and kept both. The cell below runs both so the difference is on the page."""))

C.append(CODE("""D30 = RES / "30_trigger_audit"
R30 = [json.loads(l) for l in open(D30 / "records.jsonl")]
wrong = lambda r: r["pred"] != r["truth"]; conseq = lambda r: r["pred_outcome"] != r["gold_outcome"]; blind = lambda r: conseq(r) and r["feed"] is None
susp_conf = lambda r: 1 - r["conf"]; susp_nli = lambda r: (1 - r["nli_entail"]) if r["pred"] == "airline" else r["nli_entail"]
def audit(limit, rate=0.30, show=True):
    cal = [r for r in R30 if r["split"] == "cal"]; test = [r for r in R30 if r["split"] == "test"]
    for r in R30: r["over_limit"] = r["pred_pay"] > limit if "pred_pay" in r else r["pay_pred"] > limit
    code = lambda r: r["feed_contradicts"] or r["over_limit"]
    def pick(score, rt): s = np.sort([score(r) for r in cal])[::-1]; return s[int(rt * len(s)) - 1]
    def union(score):
        rest = [score(r) for r in cal if not code(r)]; need = int(rate * len(cal)) - sum(code(r) for r in cal)
        return float("inf") if need <= 0 else sorted(rest)[::-1][need - 1]
    tc, tn, uc, un, tc2, tn2 = pick(susp_conf, rate), pick(susp_nli, rate), union(susp_conf), union(susp_nli), pick(susp_conf, 0.18), pick(susp_nli, 0.18)
    trig = {f"code rules (feed contradiction, amount over {limit})": code, "classifier confidence": lambda r: susp_conf(r) >= tc,
            "entailment checker (disagrees with the model)": lambda r: susp_nli(r) >= tn, "code rules or confidence": lambda r: code(r) or susp_conf(r) >= uc,
            "code rules or entailment checker": lambda r: code(r) or susp_nli(r) >= un, "confidence or entailment checker": lambda r: susp_conf(r) >= tc2 or susp_nli(r) >= tn2}
    nc, nb_ = sum(map(conseq, test)), sum(map(blind, test)); out = {}
    if show: print(f"LIMIT {limit}: test wrong reasons {sum(map(wrong, test))}, consequential {nc}, of those code-blind (no feed) {nb_}\\n{'trigger':50s} {'escalates':>9s} {'all consequential':>26s} {'code-blind consequential':>28s}  verdict (lower bound > rate + 0.10)")
    for name, f in trig.items():
        fl = [f(r) for r in test]; rt = float(np.mean(fl)); ka = sum(x and conseq(r) for x, r in zip(fl, test)); kb = sum(x and blind(r) for x, r in zip(fl, test)); la, ha = wilson(ka, nc); lb, hb = wilson(kb, nb_)
        out[name] = dict(rate=rt, recall=ka / nc, blind=kb / nb_, lo=lb)
        if show: print(f"{name:50s} {rt:9.3f} {ka/nc:6.3f} ({la:.3f} to {ha:.3f}) {kb/nb_:6.3f} ({lb:.3f} to {hb:.3f})  {'BEATS random' if lb > rt + 0.10 else 'does not clear the bar'}")
    if show: print(f"{'random escalation':50s} {rate:9.3f} {rate:6.3f}\\n")
    return out
o1000 = audit(1000); o2500 = audit(2500)"""))

C.append(MD("""The code rules alone are no better than random on the code-blind errors (recall 0.171 at an escalation rate of 0.208), which follows from how they work: the feed rule cannot fire when the feed is missing. The classifier's confidence and the entailment checker both clear the pre-set bar. Next cell: where the errors are, because the rate at which each trigger finds them differs between messages that state a reason and messages that do not."""))

C.append(CODE("""test = [r for r in R30 if r["split"] == "test"]
for nm, sel in (("no reason stated", lambda r: r["ambiguous"]), ("reason stated", lambda r: not r["ambiguous"])):
    rr = [r for r in test if sel(r)]
    print(f"{nm:17s} n {len(rr):4d}, wrong reason {sum(map(wrong, rr)):3d} ({sum(map(wrong, rr))/len(rr):.3f}), consequential {sum(map(conseq, rr)):3d}")
tc = np.sort([susp_conf(r) for r in R30 if r["split"] == "cal"])[::-1]; tc = tc[int(0.30 * len(tc)) - 1]
tn = np.sort([susp_nli(r) for r in R30 if r["split"] == "cal"])[::-1]; tn = tn[int(0.30 * len(tn)) - 1]
for nm, sel in (("no reason stated", lambda r: r["ambiguous"]), ("reason stated", lambda r: not r["ambiguous"])):
    cons = [r for r in test if conseq(r) and sel(r)]
    print(f"consequential errors, {nm}: n {len(cons)}; confidence trigger catches {sum(susp_conf(r) >= tc for r in cons)}, entailment checker {sum(susp_nli(r) >= tn for r in cons)}")
print("(the 30% thresholds are the same ones as above)")"""))

C.append(CODE("""recorded(D30 / "analysis_limit2500.out", "0.171 (0.112 to 0.252)", "0.910 (0.842 to 0.950)", "0.712 (0.621 to 0.788)", "ambiguous 121/121 (1.000)", "stated 69/76 (0.908")
recorded(D30 / "analysis_limit1000.out", "AUTO-APPROVE LIMIT 1000")
Image(filename=str(D30 / "trigger_audit.png"))"""))

C.append(MD("""**What section 2 says.** On 111 consequential errors that no code rule can see, the code rules found 17% (about their own 21% escalation rate, so no better than random), the classifier's confidence found 91% at a 32% escalation rate, and the entailment checker 71% at 31%. The two model-based signals fail on different messages: confidence is perfect when the message states no reason (121 of 121) and weaker when it does (61 of 76); the entailment checker is the reverse (69 of 76 where a reason is stated, 69 of 121 where none is). Combining them gave 84% of the code-blind errors.

**Limits.** One author wrote the 25 phrasings; the 20% of messages with no stated reason are there by design and carry most of the errors; confidence is easy to read where a model is unsure, and the second probe shows it fails where a model is sure and wrong. The entailment hypothesis was tried in one wording. The first auto-approve limit was changed after seeing it escalate 64% of cases (both outputs are in the repo)."""))

# ---------------------------------------------------------------- section 3
C.append(MD("""## 3. A cascade inside a fixed plan (probe 31)

**The setup.** A refund flow whose plan is fixed in code (`flow.py`: booking lookup, airline feed, the refund policy of notebook 07, a human for amounts above 2,500). Three steps read the customer's message, and only these use a model:

- `ref`: which of two booking references the customer wants refunded (asked only when the message holds two).
- `reason`: who cancelled: `airline`, `customer` or `not_stated`.
- `conflict`: does the message say the booking's travel date is wrong, `yes` or `no`.

**Task success** is the final outcome and amount equal to the gold run of the same plan. Small tier: bge-small embeddings plus one logistic regression per decision, with a confidence trigger (escalate the 25% least confident per decision on calibration) and, for `reason`, the entailment checker from section 2. Large model: Claude Haiku 5.5, one closed-list call per decision, answers recorded once and replayed. 600 test scenarios.

**Pre-set kill criteria** for the confidence-plus-entailment cascade (from `PROTOCOL.md`): (a) success more than 3 points below the large model alone; (b) the large model handles more than 50% of decisions; (c) more than 10% of consequential small-model errors not escalated; (d) large-model calls above 60% of the large model alone."""))

C.append(CODE("""import sys
D31 = RES / "31_agent_step_cascade"; sys.path.insert(0, str(D31))
from flow import run_flow, reached
S31 = json.load(open(D31 / "scenarios.json")); CAL, TEST = S31["cal"], S31["test"]
H = {r["id"]: r for r in map(json.loads, open(D31 / "head_outputs.jsonl"))}
NLI = {r["id"]: r["nli_entail"] for r in map(json.loads, open(D31 / "nli.jsonl"))}
LLM = {(j["id"], j["decision"]): j for j in map(json.loads, open(D31 / "llm_answers.jsonl"))}
DEC = ("ref", "reason", "conflict")
def llm(sc, d):
    if d == "ref" and not sc["two"]: return "first"
    j = LLM.get((sc["id"], d)); return j["answer"] if j and j["answer"] else None
def small(sc, d): return H[sc["id"]][d]["pred"] if (d != "ref" or sc["two"]) else "first"
def sconf(sc, d): return 1 - H[sc["id"]][d]["conf"]
def snli(sc): e = NLI[sc["id"]]; return (1 - e) if H[sc["id"]]["reason"]["pred"] == "airline" else e
def thr(vals, rate): v = sorted(vals)[::-1]; return v[max(int(rate * len(v)) - 1, 0)]
T_CONF = {d: thr([sconf(sc, d) for sc in CAL if d != "ref" or sc["two"]], 0.25) for d in DEC}; T_NLI = thr([snli(sc) for sc in CAL], 0.12)
esc_conf = lambda sc, d: sconf(sc, d) >= T_CONF[d]
esc_both = lambda sc, d: esc_conf(sc, d) or (d == "reason" and snli(sc) >= T_NLI)
esc_ref = lambda sc, d: d == "ref" or esc_both(sc, d)      # added AFTER the main run: always send the booking decision to the large model
def decisions(sc, who, esc=None):
    dec, e = {}, {}
    for d in DEC:
        e[d] = bool(esc and esc(sc, d) and (d != "ref" or sc["two"])); a = llm(sc, d) if (who == "llm" or e[d]) else small(sc, d); dec[d] = a if a is not None else "INVALID"
    return dec, e
def success(sc, dec):
    try: return run_flow(sc, dec) == run_flow(sc, sc["gold"])
    except Exception: return False
def ncalls(sc, dec, who, e):
    asked = reached(sc, {k: (v if v != "INVALID" else "first") for k, v in dec.items()}); return sum(1 for d in asked if who == "llm" or e[d]), len(asked)
ARMS = {"1 large model only": ("llm", None), "2 small models only": ("small", None), "3 cascade, confidence": ("small", esc_conf),
        "4 cascade, confidence + entailment": ("small", esc_both), "6 arm 4 + always escalate `ref` (post hoc)": ("small", esc_ref)}
res = {}
for name, (who, esc) in ARMS.items():
    ok, nc, nr = [], [], []
    for sc in TEST:
        dec, e = decisions(sc, who, esc); ok.append(success(sc, dec)); c, r = ncalls(sc, dec, who, e); nc.append(c); nr.append(r)
    res[name] = dict(ok=np.array(ok), calls=np.array(nc), read=np.array(nr))
cost = np.mean([j["cost_usd"] for j in LLM.values() if j.get("cost_usd")]); n = len(TEST)
print(f"{n} test scenarios; large model {sorted({m for j in LLM.values() for m in (j.get('model') or [])})}, mean reported cost per call ${cost:.6f}\\n")
print(f"{'arm':44s} {'success':>8s} {'Wilson 95%':>16s} {'calls per 1,000 tasks':>22s} {'LLM $ per 1,000 tasks':>22s}")
for name, r in res.items():
    k = int(r["ok"].sum()); lo, hi = wilson(k, n); print(f"{name:44s} {k/n:8.3f} {lo:7.3f} to {hi:5.3f} {1000*r['calls'].mean():22.0f} {1000*r['calls'].mean()*cost:22.2f}")"""))

C.append(CODE("""base = res["1 large model only"]; rng = random.Random(0)
clusters = {}
for i, sc in enumerate(TEST): clusters.setdefault(sc["phrase_ids"]["reason"], []).append(i)
keys = list(clusters)
def boot(a, b, B=2000):
    v = []
    for _ in range(B):
        idx = [i for k in rng.choices(keys, k=len(keys)) for i in clusters[k]]; v.append(a[idx].mean() - b[idx].mean())
    v.sort(); return v[int(0.025 * B)], v[int(0.975 * B) - 1]
print("difference in success from the large model alone (bootstrap clustered by reason phrasing; exact McNemar)")
for name, r in res.items():
    if name.startswith("1"): continue
    ob = int((base["ok"] & ~r["ok"]).sum()); orr = int((~base["ok"] & r["ok"]).sum()); lo, hi = boot(r["ok"], base["ok"])
    print(f"{name:44s} {r['ok'].mean()-base['ok'].mean():+.3f} ({lo:+.3f} to {hi:+.3f}); only large model right {ob}, only this arm right {orr}, p {binom2(ob, ob + orr) if ob + orr else 1.0:.3f}")"""))

C.append(MD("""The cascade is 2 points below the large model alone, with a quarter of the calls. The next cell finds out why, decision by decision: for each wrong small-model decision it asks whether the final outcome changes (consequential) and whether the trigger sent it to the large model."""))

C.append(CODE("""def wrong_decisions(d):
    for sc in TEST:
        if (d == "ref" and not sc["two"]) or d not in reached(sc, sc["gold"]): continue
        yield sc, small(sc, d) != sc["gold"][d]
tot_c = esc4 = esc6 = 0
for d in DEC:
    read = wr = cons = c3 = c4 = 0
    for sc, w in wrong_decisions(d):
        read += 1
        if not w: continue
        wr += 1; is_c = not success(sc, {**sc["gold"], d: small(sc, d)}); cons += is_c; c3 += is_c and esc_conf(sc, d); c4 += is_c and esc_both(sc, d)
        tot_c += is_c; esc4 += is_c and esc_both(sc, d); esc6 += is_c and esc_ref(sc, d)
    print(f"{d:9s} read {read:4d}, small model wrong {wr:3d} ({wr/read:.3f}), consequential {cons:3d}; consequential escalated by confidence {c3}/{cons}, by confidence + entailment {c4}/{cons}")
print(f"all decisions: consequential errors {tot_c}; not escalated by arm 4: {tot_c-esc4} ({(tot_c-esc4)/tot_c:.3f}); by arm 6: {tot_c-esc6} ({(tot_c-esc6)/tot_c:.3f})")
a4, a6 = res["4 cascade, confidence + entailment"], res["6 arm 4 + always escalate `ref` (post hoc)"]
lo4, hi4 = boot(a4["ok"], base["ok"]); lo6, hi6 = boot(a6["ok"], base["ok"])
kills = lambda a, unesc, hi: {"(a) success > 3 points below, interval below 0": (a["ok"].mean() - base["ok"].mean()) < -0.03 and hi < 0, "(b) large model on > 50% of decisions": a["calls"].sum() / a["read"].sum() > 0.5,
        "(c) > 10% of consequential errors not escalated": unesc / tot_c > 0.10, "(d) calls > 60% of large model alone": a["calls"].mean() > 0.6 * base["calls"].mean()}
for nm, a, u, hi in (("arm 4", a4, tot_c - esc4, hi4), ("arm 6", a6, tot_c - esc6, hi6)):
    print(nm, {k: ("FIRED" if v else "not fired") for k, v in kills(a, u, hi).items()})"""))

C.append(CODE("""recorded(D31 / "analysis.out", "0.957    0.937 to 0.970", "0.915    0.890 to 0.935", "0.935    0.912 to 0.952", "0.962    0.943 to 0.974", "2090", "532", "850",
         "ref       read  246, small wrong  40 (0.163), consequential  32", "(c) more than 10% of consequential wrong small decisions not escalated: FIRED")
Image(filename=str(D31 / "agent_step_cascade.png"))"""))

C.append(MD("""### The fresh split

Arm 6 was added after the main run, once the cell above showed that the `ref` decision held 32 of the 52 consequential errors and the trigger caught 6 of them. A rule chosen after seeing the result is tested on data it has not seen: `confirm/` holds 600 fresh scenarios (seed 32) scored with the thresholds fixed on the first calibration split. The cell prints the recorded analysis of that run (its bootstrap intervals use another random stream than the cell above, so the last digit of an interval can differ by 0.001)."""))

C.append(CODE("""lines = (D31 / "confirm" / "analysis.out").read_text().splitlines()
print("\\n".join(l[:230] for l in lines[:1] + lines[4:12] + [l for l in lines[12:] if l.startswith(("ref ", "reason ", "conflict ", "arm 6", "all decisions", "(a)", "(b)", "(c)", "(d)"))]))"""))

C.append(MD("""**What section 3 says.** The large model alone got 95.7% (Wilson 93.7 to 97.0) on 600 test scenarios and 95.3% on the fresh 600, with about 2,090 calls per 1,000 tasks. Small models alone got 91.5% and 93.0%. The cascade by confidence plus entailment got 93.5% and 93.3% at about a quarter of the calls, and fails the pre-set criterion (c): 54% (main run) and 67% (fresh run) of its consequential small-model errors were never escalated, and in the fresh run it did no better than random escalation at the same rate. The cause is one decision. The small model picks the wrong booking on 16% of the messages that hold two references, and it is confident when it is wrong (the trigger escalated 6 of the 32 consequential errors), while the date-dispute head's errors are uncertain ones (16 of 17 caught).

Sending the booking decision to the large model unconditionally (arm 6, added after seeing this) gave 96.2% and 96.0%, at about 40% of the calls and cost, and passed all four criteria on the fresh split (4 of 42 consequential errors unescalated, 9.5%, against a limit of 10%).

**The rule for your system.** Measure each decision's confident-wrong rate before choosing its trigger. Send a decision to the large model unconditionally when the small head's error rate on it is high and its errors are confident; use a confidence trigger where the errors are uncertain. Section 2's confidence trigger worked for the same reason: its errors were uncertain ones.

**Limits.** Synthetic wording from one author, one large model (Claude Haiku 5.5, recorded answers; it disagreed with 18 of 246 booking labels, 28 of 600 reasons and 12 of 600 date disputes), three decisions, no follow-up dialogue, and an arm chosen after the result (the fresh split confirms it, but it comes from the same generator). Version 1 of the generator had ambiguous clauses and labelled the booking by A/B instead of mention order. The large model's 112 disagreements out of 1,446 exposed it before any arm was scored; the clauses were reworded, 99 test messages re-recorded and the heads retrained (version 1 files are kept in the folder). Timings in the README came from a machine with a load average of 7 to 99 and are an upper bound."""))


# ---------------------------------------------------------------- section 4
C.append(MD("""## 4. Does MiniCheck add to the cross-encoder score? (probe 32, outline entry 4.3d)

**The setup.** The 197 Meridian questions of notebook 15. Qwen3-1.7B answers each from its top reranked passage, or replies "The documents do not say", which a rule releases without a check (69 of 197). For the other 128 answers: MiniCheck gives P(supported) of (passage, answer), and the cross-encoder of notebook 15 gives P(passage relevant to the question). A bad answer is a non-refusal answer to an unanswerable question (17, bad by construction) or an answer a Claude Haiku judge marks incorrect against the gold document (19). **Pre-set kill criterion:** the idea is dead if the interval of AUROC(combined) minus AUROC(MiniCheck alone) includes zero. The combined score is a logistic regression fitted out-of-fold."""))

C.append(CODE("""D32 = RES / "32_minicheck_crossencoder"
Q32 = {q["id"]: q for q in json.load(open(D32 / "questions.json"))}; L32 = {l["id"]: l for l in map(json.loads, open(D32 / "labels.jsonl"))}; MC32 = {m["id"]: m["mc"] for m in map(json.loads, open(D32 / "mc.jsonl"))}
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
FLIP = {"e14", "e11", "e08", "x001"}    # four judged-bad answers I read as acceptable (sensitivity only)
def scores32(flip):
    ids = [i for i in L32 if L32[i]["label"] in ("good", "bad")]; y = np.array([(L32[i]["label"] == "bad") and not (flip and i in FLIP) for i in ids], dtype=int)
    mc = np.array([MC32[i] for i in ids]); ce = np.array([Q32[i]["rel_top"] for i in ids]); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    X = np.c_[lg(mc), lg(ce)]; oof = np.zeros(len(y))
    for seed in range(20):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y): oof[te] += LogisticRegression(C=1.0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] / 20
    return y, {"cross-encoder": -ce, "MiniCheck": -mc, "combined": oof}
au32 = lambda p, n: float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))
for flip in (False, True):
    y, S32 = scores32(flip); n = len(y); r32 = random.Random(0); boots = {k: [] for k in S32}; dif = {"combined - MiniCheck": [], "combined - cross-encoder": []}
    for _ in range(1000):
        idx = np.array([r32.randrange(n) for _ in range(n)])
        if y[idx].sum() in (0, n): continue
        a = {k: au32(v[idx][y[idx] == 1], v[idx][y[idx] == 0]) for k, v in S32.items()}
        for k in S32: boots[k].append(a[k])
        dif["combined - MiniCheck"].append(a["combined"] - a["MiniCheck"]); dif["combined - cross-encoder"].append(a["combined"] - a["cross-encoder"])
    print("PRIMARY labels" if not flip else "SENSITIVITY: four judged-bad answers relabeled acceptable", f"({n} answers, {y.sum()} bad)")
    for k, v in S32.items(): print(f"   AUROC {k:14s} {au32(v[y == 1], v[y == 0]):.3f} (95% {np.percentile(boots[k], 2.5):.3f} to {np.percentile(boots[k], 97.5):.3f})")
    for k, v in dif.items(): print(f"   {k:26s} {np.mean(v):+.3f} (95% {np.percentile(v, 2.5):+.3f} to {np.percentile(v, 97.5):+.3f})")"""))

C.append(CODE("""recorded(D32 / "analysis.out", "AUROC mc        0.816 (95% bootstrap over answers 0.719 to 0.897)", "AUROC ce        0.732", "AUROC combined  0.825", "difference combined-mc  +0.010 (95% -0.034 to +0.052)", "SENSITIVITY")"""))

C.append(MD("""**What section 4 says.** MiniCheck alone ranks bad answers below good ones with AUROC 0.816 (0.719 to 0.897), the cross-encoder alone 0.732 (0.633 to 0.821), and the two together 0.825. The gain of the combination over MiniCheck is +0.010 (-0.034 to +0.052): the pre-set criterion fires, and the cross-encoder adds nothing detectable on this data. MiniCheck's gain over the cross-encoder (+0.082, -0.025 to +0.196) is not distinguishable from zero either, and the combined-minus-cross-encoder interval flips between excluding and including zero when four judged-bad answers are relabeled. At a threshold that passes 90% of good answers the combination catches 24 of 36 bad answers, MiniCheck 19, the cross-encoder 15 (Wilson intervals overlap).

**Limits.** 197 questions from one author, 31 documents, one 1.7B generator, 128 scored answers with 36 bad, 17 of them bad by construction (MiniCheck passes about half of those, mean score 0.47). The answerable labels come from a Haiku judge; I read all 19 bad labels and 6 good ones and found 4 debatable. Refusals phrased in other words than the exact sentence reach the checker (x001)."""))

# ---------------------------------------------------------------- section 5
C.append(MD("""## 5. The same cascade on free-wording messages (probe 34)

Probe 31 found its booking rule after seeing the result, and confirmed it on the same phrase-bank generator. Probe 34 replaces the phrase banks: Claude Haiku writes each message in its own words from the same scenario specification (seven voices; the booking references verbatim and in a stated order), for 394 of the 400 first scenarios of the fresh seed-32 split (6 failed the reference-order check). The small tier is trained exactly as before and its thresholds come from probe 31's calibration split. **No real customer message exists in this project: these are still synthetic, from a second writer.** I read the 32 disagreements between the large model and the gold labels before scoring and changed none (`label_review.md`)."""))

C.append(CODE("""D34 = RES / "34_agent_cascade_free_wording"
T34 = json.load(open(D34 / "scenarios.json"))["test"]
H34 = {r["id"]: r for r in map(json.loads, open(D34 / "head_outputs.jsonl"))}; N34 = {r["id"]: r["nli_entail"] for r in map(json.loads, open(D34 / "nli.jsonl"))}
L34 = {(j["id"], j["decision"]): j for j in map(json.loads, open(D34 / "llm_answers.jsonl"))}
# the probe 31 definitions are reused as they stand; only the scenario list and the recorded outputs change
H_31, N_31, LLM_31, TEST_31 = H, NLI, LLM, TEST
H = {**{k: v for k, v in H_31.items() if k.startswith("cal-")}, **H34}; NLI = {**{k: v for k, v in N_31.items() if k.startswith("cal-")}, **N34}; LLM = L34; TEST = T34
for d, labs in (("ref", None), ("reason", None), ("conflict", None)):
    rows = [sc for sc in TEST if d != "ref" or sc["two"]]
    print(f"head {d:9s} accuracy {np.mean([H[sc['id']][d]['pred'] == sc['gold'][d] for sc in rows]):.3f} on {len(rows)} free-wording messages")
res = {}
for name, (who, esc) in ARMS.items():
    ok, nc, nr = [], [], []
    for sc in TEST:
        dec, e = decisions(sc, who, esc); ok.append(success(sc, dec)); c, r = ncalls(sc, dec, who, e); nc.append(c); nr.append(r)
    res[name] = dict(ok=np.array(ok), calls=np.array(nc), read=np.array(nr))
cost = np.mean([j["cost_usd"] for j in LLM.values() if j.get("cost_usd")]); n = len(TEST)
print(f"\\n{n} scenarios; mean cost per large-model call ${cost:.6f}\\n{'arm':44s} {'success':>8s} {'Wilson 95%':>16s} {'calls per 1,000 tasks':>22s} {'share of read decisions escalated':>34s}")
for name, r in res.items():
    k = int(r["ok"].sum()); lo, hi = wilson(k, n); print(f"{name:44s} {k/n:8.3f} {lo:7.3f} to {hi:5.3f} {1000*r['calls'].mean():22.0f} {r['calls'].sum()/r['read'].sum():34.3f}")"""))

C.append(CODE("""base = res["1 large model only"]; a4, a6 = res["4 cascade, confidence + entailment"], res["6 arm 4 + always escalate `ref` (post hoc)"]
cl = {}
for i, sc in enumerate(TEST): cl.setdefault(sc["voice"], []).append(i)
kk = list(cl); rg = random.Random(0)
def boot34(a, b, B=2000):
    v = []
    for _ in range(B):
        idx = [i for k in rg.choices(kk, k=len(kk)) for i in cl[k]]; v.append(a[idx].mean() - b[idx].mean())
    v.sort(); return v[int(0.025 * B)], v[int(0.975 * B) - 1]
tot = u4 = u6 = 0
for d in DEC:
    read = wr = cons = c4 = 0
    for sc, w in wrong_decisions(d):
        read += 1
        if not w: continue
        wr += 1; ic = not success(sc, {**sc["gold"], d: small(sc, d)}); cons += ic; c4 += ic and esc_both(sc, d); tot += ic; u4 += ic and not esc_both(sc, d); u6 += ic and not esc_ref(sc, d)
    print(f"{d:9s} read {read:4d}, small wrong {wr:3d} ({wr/read:.3f}), consequential {cons:3d}, escalated by confidence + entailment {c4}/{cons}")
print(f"consequential errors {tot}; not escalated by arm 4: {u4} ({u4/tot:.3f}); by arm 6: {u6} ({u6/tot:.3f})")
for nm, a in (("arm 4", a4), ("arm 6", a6)):
    lo, hi = boot34(a["ok"], base["ok"]); print(f"{nm}: success minus large model alone {a['ok'].mean()-base['ok'].mean():+.3f} (bootstrap clustered by voice {lo:+.3f} to {hi:+.3f}); share of read decisions escalated {a['calls'].sum()/a['read'].sum():.3f}; calls {a['calls'].mean()/base['calls'].mean():.3f} of the large model alone")
H, NLI, LLM, TEST = H_31, N_31, LLM_31, TEST_31"""))

C.append(CODE("""recorded(D34 / "analysis.out", "0.964    0.941 to 0.979", "0.845    0.806 to 0.878", "0.916    0.885 to 0.940", "0.967    0.944 to 0.981", "arm 6 (post hoc): consequential wrong small decisions not escalated 4 (0.062)",
         "(a) success more than 3 points below LLM-only with the interval's upper end below 0: FIRED", "(b): FIRED")"""))

C.append(MD("""**What section 5 says.** On free wording the small heads get worse (booking 77% right against about 85% on phrase-bank messages, reason 83% against about 94%), so the cascade falls to 91.6% against 96.4% for the large model alone (4.8 points, bootstrap -6.3 to -3.3), and 41% of its consequential errors are not escalated. The booking decision is still the miss (4 of 26 consequential errors escalated). Sending it to the large model unconditionally gives 96.7%, a tie with the large model alone (+0.3, -0.6 to +1.0), with 6% of consequential errors unescalated (limit 10%). The cost criterion fails: the large model now handles 57% of read decisions (limit 50%) and 57% of the large model's calls, because the less certain heads escalate 40% of decisions under thresholds set on phrase-bank messages.

**Limits.** Synthetic messages from one hosted writer in the same model family as the large model that reads them. 26 of the 32 large-model disagreements are messages that ask to cancel without a reason (gold `not_stated`) and that the large model reads as the customer's choice, so the `reason` label itself is ambiguous in free wording. The rule keeps accuracy and the miss rate; the saving it gives depends on how well the small heads know the wording. Real customer messages remain untested."""))


# ---------------------------------------------------------------- section 6
C.append(MD("""## 6. Claim splitting with a second writer, pronouns and folded-in claims (probe 33)

Probe 29's answers were one author's templates. Here Claude Haiku words the 39 round-1 claim groups again in three styles: free `paraphrase`; `pronoun` (each later sentence opens with "It", "That", "Those" and so on); `implied` (each claim folded into advice or a consequence, no standalone claim sentence). The writer also returns each claim as a self-contained sentence, which is the oracle `gold` list. The same checker and the same four ways of cutting the answer as section 1; 234 answers."""))

C.append(CODE("""D33 = RES / "33_claim_splitting_second_writer"
A33 = {a["id"]: a for a in json.load(open(D33 / "answers_v2.json"))}; S33 = {r["id"]: r for r in map(json.loads, open(D33 / "scores.jsonl"))}
ids33 = [i for i in A33 if i in S33]; sc33 = lambda i, m: min(S33[i][m])
def au33(sub, m): return auroc([sc33(i, m) for i in sub if A33[i]["kind"] == "bad"], [sc33(i, m) for i in sub if A33[i]["kind"] == "clean"])
rg33 = random.Random(0)
print(f"{len(ids33)} answers scored")
print(f"{'style':11s} {'whole':>7s} {'sentence':>9s} {'Qwen list':>10s} {'oracle':>7s}   differences (95% bootstrap over groups)")
for st in ("all", "paraphrase", "pronoun", "implied"):
    sub = [i for i in ids33 if st == "all" or A33[i]["style"] == st]; g33 = collections.defaultdict(list)
    for i in sub: g33[(A33[i]["style"], A33[i]["group"])].append(i)
    ks = list(g33); d = {"sentence-whole": [], "Qwen-sentence": []}
    for _ in range(1000):
        s = [i for k in rg33.choices(ks, k=len(ks)) for i in g33[k]]; w, r_, l_ = au33(s, "whole"), au33(s, "rule"), au33(s, "llm"); d["sentence-whole"].append(r_ - w); d["Qwen-sentence"].append(l_ - r_)
    diffs = "; ".join(f"{k} {np.mean(v):+.3f} ({np.percentile(v, 2.5):+.3f} to {np.percentile(v, 97.5):+.3f})" for k, v in d.items())
    print(f"{st:11s} {au33(sub, 'whole'):7.3f} {au33(sub, 'rule'):9.3f} {au33(sub, 'llm'):10.3f} {au33(sub, 'gold'):7.3f}   {diffs}")
for st in ("paraphrase", "pronoun", "implied"):
    sub = [i for i in ids33 if A33[i]["style"] == st]; clean = [i for i in sub if A33[i]["kind"] == "clean"]
    print(f"{st:11s} supported answers flagged at 0.5: " + ", ".join(f"{m} {sum(sc33(i, m) < 0.5 for i in clean)}/{len(clean)}" for m in METHODS) + "; claim count right: " + ", ".join(f"{nm} {sum(len(S33[i][k]) == A33[i]['n_claims'] for i in sub)}/{len(sub)}" for nm, k in (("sentence", "rule_claims"), ("Qwen", "llm_claims"))))"""))

C.append(CODE("""recorded(D33 / "analysis.out", "0.819 (0.775 to 0.859)", "0.892 (0.856 to 0.925)", "0.898 (0.864 to 0.930)", "0.945 (0.920 to 0.969)", "0.702 (0.615 to 0.797)", "llm: right number of claims on 55/78, too few 0, too many 23")"""))

C.append(MD("""**What section 6 says.** Splitting still beats the whole answer in every style (sentence split minus whole +0.074 over all 234 answers, +0.028 to +0.121), so probe 29's main result survives a second writer, pronouns and folded-in claims. The language-model claim list gained nothing over cutting at sentence ends in any style (+0.006 overall, -0.002 to +0.016): it does not restate pronouns, and on `implied` answers it lists advice as claims (23 of 78 over-split). The wording costs the absolute level. On `implied` answers the sentence split falls to 0.828 and both splitters flag 95% of supported answers at 0.5, while the oracle's self-contained claims stay at 0.947. Two predictions written beforehand were wrong: splitting did not lose its advantage on pronoun and implied answers, and the language-model list did not win there.

**Limits.** A second LLM writer; the same 39 fact groups; labels by construction (numbers and style checked, not meaning); forced, sometimes awkward pronouns; 39 groups per style, so the per-style intervals are wide. No real answers."""))

nb.cells = C
client = NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": "."}})
client.execute()
nbformat.write(nb, "19_checking_claims_and_escalating.ipynb")
print("wrote 19_checking_claims_and_escalating.ipynb with", len(nb.cells), "cells")
