"""Route Meridian test messages with Kev-4B through llama.cpp /v1/systemone.

Usage: python -I run_kev.py CONDITION N OUT.jsonl [PORT]
CONDITION: original | reversed | reworded
Prints one line per message, flushed.
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2]) + "/"
cond, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
port = sys.argv[4] if len(sys.argv) > 4 else "8091"
URL = f"http://127.0.0.1:{port}/v1/systemone"

desc = json.load(open(REPO + "route_descriptions.json"))
reworded = {
    "baggage_claim": "Someone's suitcase or bag was lost, arrived late, "
    "came back damaged or had items taken, and they want it found or "
    "paid for.",
    "cancellation_request": "Someone wants to call off a trip, flight, hotel "
    "stay or other reservation they already booked.",
    "out_of_scope": "Anything unrelated to a reservation or a travel issue, "
    "such as small talk, another company's business, or something "
    "a travel agency cannot help with.",
    "payment_dispute": "Someone challenges a payment: charged twice, a "
    "transaction they do not recognize, or the wrong amount billed to "
    "their card.",
    "rebooking_request": "Someone wants to move an existing booking to "
    "another date, time or flight.",
    "refund_claim": "Someone wants their money returned for something they "
    "paid for, for example a cancelled service, a missed flight or a fee.",
    "service_complaint": "Someone is unhappy with how they were treated, "
    "such as a rude or unhelpful agent or a bad experience, and asks for "
    "no particular action.",
    "visa_entry_question": "Someone asks what visas, passports, vaccinations "
    "or other documents they need to enter a country.",
}
labels = sorted(desc)
if cond == "original":
    crit = {k: desc[k] for k in labels}
elif cond == "reversed":
    crit = {k: desc[k] for k in reversed(labels)}
elif cond == "reworded":
    crit = {k: reworded[k] for k in labels}
else:
    sys.exit("unknown condition")

rows = [json.loads(line) for line in open(REPO + "meridian_triage.jsonl")]
test = [r for r in rows if r["split"] == "test"][:n]


def ask(text):
    body = {"state": "Customer message: " + text,
            "questions": {"route": {
                "type": "choice",
                "instructions": "Which department should handle this "
                                "customer message?",
                "criteria": crit}}}
    req = urllib.request.Request(URL, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        res = json.load(resp)
    return res, (time.perf_counter() - t0) * 1000


for r in test[:2]:
    ask(r["text"])
print(f"{cond}: warm-up done, timing {len(test)} messages", flush=True)

correct = 0
with open(out, "w") as f:
    for i, r in enumerate(test, 1):
        res, ms = ask(r["text"])
        a = res["answers"]["route"]
        ok = a["choice"] == r["label"]
        correct += ok
        f.write(json.dumps({"id": r["id"], "label": r["label"],
                            "boundary": r["boundary"], "choice": a["choice"],
                            "confidence": a.get("confidence"),
                            "probabilities": a["probabilities"], "ms": ms,
                            "load1": os.getloadavg()[0],
                            "tokens": res.get("usage", {}).get(
                                "input_tokens")}) + "\n")
        print(f"{i:3d} {r['id']:<14} {a['choice']:<20} "
              f"p={a['probabilities'][a['choice']]:.3f} "
              f"{'ok ' if ok else 'BAD'} {ms:7.0f} ms  "
              f"running {correct}/{i}  "
              f"load {os.getloadavg()[0]:.1f}", flush=True)
