"""Send Meridian test messages to a Kev server; one flushed line per message. Usage: probe.py <arm A|B> <limit or 0> <out.jsonl>"""
import json, sys, time, urllib.request
arm, limit, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
routes = json.load(open("routes.json"))
rows = [json.loads(l) for l in open("test.jsonl")]
rows = rows[: limit or None]
done = set()
try:
    done = {json.loads(l)["id"] for l in open(out)}
except FileNotFoundError:
    pass
crit = routes if arm == "A" else {k: None for k in routes}
f = open(out, "a")
for i, r in enumerate(rows):
    if r["id"] in done:
        continue
    body = {"state": r["text"], "model": "kev-latest",
            "questions": {"route": {"type": "choice", "instructions": "Which kind of request is this customer message?", "criteria": crit}}}
    req = urllib.request.Request("http://127.0.0.1:8009/v1/systemone", json.dumps(body).encode(), {"content-type": "application/json"})
    t = time.time()
    try:
        a = json.load(urllib.request.urlopen(req, timeout=300))["answers"]["route"]
        pred, conf, probs = a["choice"], a["confidence"], a["probabilities"]
        err = None
    except Exception as e:
        pred, conf, probs, err = None, None, None, str(e)[:100]
    dt = time.time() - t
    rec = {"id": r["id"], "gold": r["label"], "scenario": r["scenario"], "pred": pred, "conf": conf, "pmax": max(probs.values()) if probs else None, "probs": probs, "sec": round(dt, 3), "err": err}
    f.write(json.dumps(rec) + "\n"); f.flush()
    print(i, r["id"], r["label"], "->", pred, "pmax", rec["pmax"] and round(rec["pmax"], 2), f"{dt:.2f}s", err or "", flush=True)
