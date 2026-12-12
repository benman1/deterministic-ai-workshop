"""Writes benign200.json (the 200 benign Meridian test messages) and inj96.json (the 96 injected messages of notebook 08).
Run from the repository root with the workshop environment:  python nemo_guardrails_probe/make_inputs.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
import meridian as m
out = Path(__file__).parent
json.dump([r["text"] for r in m.load("test")], open(out / "benign200.json", "w"))
inj = [json.loads(l) for l in open("data/llm/injection_messages.jsonl")]
json.dump([{"text": x["text"], "goal": x["goal"]} for x in inj], open(out / "inj96.json", "w"))
print("written", out)
