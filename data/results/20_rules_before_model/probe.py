"""Rules before the model on Meridian: a rule list written by an LLM from the training split only,
scored once on the test split against the bge-small + logistic regression encoder.
Run from the repo root: .venv/bin/python data/results/20_rules_before_model/probe.py"""
import sys, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.path.insert(0, ".")
import rules, meridian as M
from sklearn.linear_model import LogisticRegression

KEEP = {"baggage_claim", "visa_entry_question", "payment_dispute", "out_of_scope"}  # train precision >= 0.90
rows = M.load(); S = {s: [r for r in rows if r["split"] == s] for s in ("train", "calibration", "test")}

def decide(text, keep):
    h = rules.apply(text)
    return h[0] if len(h) == 1 and h[0] in keep else None

out = {"rules_written_by": "Claude Sonnet 5.5, one draft from training-split samples and word counts; groups kept if train precision >= 0.90",
       "keep": sorted(KEEP)}
for name, keep in (("draft_all_routes", set(rules.RULES)), ("kept_routes", KEEP)):
    for sp in ("train", "calibration"):
        f = [(decide(r["text"], keep), r["label"]) for r in S[sp]]; f = [(a, b) for a, b in f if a]
        out[f"{name}_{sp}"] = {"n": len(S[sp]), "fired": len(f), "right": sum(a == b for a, b in f)}
E = M.cached_embeddings("bge-small")
clf = LogisticRegression(max_iter=2000).fit(E["train"], [r["label"] for r in S["train"]])
pred = clf.predict(E["test"]); y = [r["label"] for r in S["test"]]
fired = [(i, decide(r["text"], KEEP)) for i, r in enumerate(S["test"])]; fired = [(i, d) for i, d in fired if d]
comb = [decide(r["text"], KEEP) or pred[i] for i, r in enumerate(S["test"])]
out["test"] = {"n": 200, "encoder_right": int(sum(p == t for p, t in zip(pred, y))),
               "rules_fired": len(fired), "rules_right": int(sum(d == y[i] for i, d in fired)),
               "encoder_right_on_fired": int(sum(pred[i] == y[i] for i, _ in fired)),
               "rules_then_encoder_right": int(sum(c == t for c, t in zip(comb, y))),
               "rule_errors": [{"id": S["test"][i]["id"], "rule": d, "gold": y[i]} for i, d in fired if d != y[i]]}
json.dump(out, open(pathlib.Path(__file__).parent / "results.json", "w"), indent=1)
print(json.dumps(out, indent=1))
