"""Refund extraction probe, step 1: draw booking specs (the facts) and the outcome code gives for each.
The messages that state these facts are written separately (messages.jsonl). 
    .venv/bin/python refund_extraction_specs.py          # the first 60 specs (seed 20261210): 48 complete, 12 leave one fact out
    .venv/bin/python refund_extraction_specs.py --more   # 240 more (seed 20261211), ids 60 to 299: 192 complete, 48 leave one fact out
"""
import json, random, sys
from datetime import date, timedelta
from pathlib import Path
OUT = Path("data/results/44_refund_extraction"); OUT.mkdir(parents=True, exist_ok=True)
FIELDS = ("fare", "cancelled_by", "cancel_date", "departure_date")

def outcome(fare, by, days):
    if by == "airline": return "full"
    if days < 2: return "deny"
    if fare == "flexible" or days >= 14: return "full"
    return "partial"

def decide(f):
    """Outcome from extracted fields; 'ask' when the missing facts could change it. Code, not the model."""
    fares = [f["fare"]] if f["fare"] else ["standard", "flexible"]
    bys = [f["cancelled_by"]] if f["cancelled_by"] else ["customer", "airline"]
    if f["departure_date"] and f["cancel_date"]:
        dayss = [(date.fromisoformat(f["departure_date"]) - date.fromisoformat(f["cancel_date"])).days]
    else: dayss = range(0, 61)
    outs = {outcome(a, b, d) for a in fares for b in bys for d in dayss}
    return outs.pop() if len(outs) == 1 else "ask"

def generate(seed, reps, n_random, missing_reps, start_id=0):
    rng = random.Random(seed)
    specs = []
    days_pool = [1, 2, 13, 14] * reps + [rng.randint(0, 60) for _ in range(n_random)]
    n_thr = 4 * reps
    for i, d in enumerate(days_pool):
        by = "airline" if (i >= n_thr and i % 8 == 0) else "customer"
        fare = "standard" if (i < n_thr or i % 3 == 0) else rng.choice(["standard", "flexible"])
        cancel = date(2026, 3, 1) + timedelta(days=rng.randint(0, 230))
        specs.append(dict(fare=fare, cancelled_by=by, cancel_date=cancel.isoformat(), departure_date=(cancel + timedelta(days=d)).isoformat(), omit=None))
    for field in list(FIELDS) * missing_reps:   # messages that leave one fact out, chosen so the missing fact could change the outcome
        while True:
            d = rng.randint(2, 13); fare = rng.choice(["standard", "flexible"])
            cancel = date(2026, 3, 1) + timedelta(days=rng.randint(0, 230))
            s = dict(fare=fare, cancelled_by="customer", cancel_date=cancel.isoformat(), departure_date=(cancel + timedelta(days=d)).isoformat(), omit=field)
            if decide({k: (None if k == field else s[k]) for k in FIELDS}) == "ask": break
        specs.append(s)
    rng.shuffle(specs)
    for i, s in enumerate(specs, start_id):
        s["id"] = i
        s["true_days"] = (date.fromisoformat(s["departure_date"]) - date.fromisoformat(s["cancel_date"])).days
        s["stated"] = {k: (None if k == s["omit"] else s[k]) for k in FIELDS}
        s["expected"] = decide(s["stated"])
    return specs

if __name__ == "__main__":
    from collections import Counter
    if "--more" in sys.argv:
        old = [json.loads(l) for l in open(OUT / "specs.jsonl")]
        assert len(old) == 60, "run without --more first, and do not run --more twice"
        specs = old + generate(20261211, 12, 144, 12, start_id=60)
    else:
        specs = generate(20261210, 3, 36, 3)
    (OUT / "specs.jsonl").write_text("\n".join(json.dumps(s) for s in specs) + "\n")
    print(len(specs), Counter(s["expected"] for s in specs), "missing-fact:", sum(bool(s["omit"]) for s in specs))
