"""Probe 33 step 2: answers_v2.json = for each round-1 group and style the second writer's answer text, paired with the clean and the bad context of probe 29.
Run from this directory after write_answers.py."""
import json
A = json.load(open("../29_claim_splitting/answers.json")); W = [json.loads(l) for l in open("written.jsonl")]
base = {(a["group"], a["kind"]): a for a in A if a["round"] == 1}
out, dropped = [], []
for w in W:
    if not w["ok"]: dropped.append((w["group"], w["style"])); continue
    for kind in ("clean", "bad"):
        b = base[(w["group"], kind)]
        out.append(dict(id=f"{w['style'][:3]}-g{w['group']:02d}{kind[0]}", style=w["style"], round=1, group=w["group"], kind=kind, n_claims=b["n_claims"], bad_index=b["bad_index"], bad_type=b["bad_type"],
                        merged=False, bad_in_merged=False, claims=w["claims"], answer=w["answer"], context=b["context"]))
json.dump(out, open("answers_v2.json", "w"), indent=1)
import collections
print(len(out), "answers;", collections.Counter((a["style"], a["kind"]) for a in out), "| dropped group-styles:", dropped)
