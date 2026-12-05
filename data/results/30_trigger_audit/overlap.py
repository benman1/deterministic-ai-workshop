"""Which consequential errors does the confidence trigger (30% of calibration) miss, and does the entailment checker (30%) catch them?"""
import json, numpy as np
R = [json.loads(l) for l in open("records.jsonl")]; CAL = [r for r in R if r["split"] == "cal"]; T = [r for r in R if r["split"] == "test"]
sc = lambda r: 1 - r["conf"]; sn = lambda r: (1 - r["nli_entail"]) if r["pred"] == "airline" else r["nli_entail"]
def thr(f): s = sorted(map(f, CAL))[::-1]; return s[int(0.3 * len(s)) - 1]
tc, tn = thr(sc), thr(sn)
cons = [r for r in T if r["pred_outcome"] != r["gold_outcome"]]
fc = [sc(r) >= tc for r in cons]; fn = [sn(r) >= tn for r in cons]
miss_c = [r for r, c in zip(cons, fc) if not c]
print(f"consequential errors {len(cons)}; confidence misses {len(miss_c)} (ambiguous {sum(r['ambiguous'] for r in miss_c)}, stated {sum(not r['ambiguous'] for r in miss_c)}); of those the entailment checker flags {sum(sn(r) >= tn for r in miss_c)}")
both = [c or n for c, n in zip(fc, fn)]
print(f"union confidence(30%) or entailment(30%): recall {sum(both)}/{len(cons)} = {sum(both)/len(cons):.3f}; escalation rate on all test scenarios {np.mean([sc(r) >= tc or sn(r) >= tn for r in T]):.3f}")
print("confidence of the missed errors (max class probability):", sorted(round(r['conf'], 3) for r in miss_c))
print("phrasings of the missed errors:", sorted(r["phrase_id"] for r in miss_c))
