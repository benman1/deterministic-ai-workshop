"""Probe 34 step 2: scenarios.json = the probe 31 fresh-split test scenarios with the second writer's text (messages that passed the reference check).
Run from this directory after write_messages.py."""
import json
S = {s["id"]: s for s in json.load(open("../31_agent_step_cascade/confirm/scenarios.json"))["test"]}
M = [json.loads(l) for l in open("messages.jsonl")]
keep = [m for m in M if m["ok"]]
test = []
for m in keep:
    s = dict(S[m["id"]]); s["text"] = m["text"]; s["voice"] = m["voice"]; s["phrase_ids"] = dict(s["phrase_ids"], reason=m["voice"]); test.append(s)
json.dump(dict(test=test), open("scenarios.json", "w"))
print(f"{len(M)} messages written, {len(keep)} kept, {len(M) - len(keep)} dropped by the reference check")
