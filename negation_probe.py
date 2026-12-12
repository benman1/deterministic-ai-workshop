"""Does similarity see negation? A NevIR-style paired test on 12 Meridian pairs.

Each pair has two documents that differ only by a negation, and two queries, one per document.
A ranker is right on a pair only if it ranks the matching document first for BOTH queries
(the "paired accuracy" of Weller et al., NevIR, arXiv:2305.07614). Random ranking scores 25%.
Run from the repo root:  python negation_probe.py
"""
import json, math, os, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

PAIRS = [  # (affirmative doc, negated doc, query for the affirmative, query for the negated)
 ("UK passport holders need a visa to enter Kenya.", "UK passport holders do not need a visa to enter Kenya.",
  "the rule that requires UK passport holders to get a visa for Kenya", "the rule that lets UK passport holders enter Kenya without a visa"),
 ("Tickets on the Saver fare are refundable.", "Tickets on the Saver fare are not refundable.",
  "Saver fare tickets can be refunded", "Saver fare tickets cannot be refunded"),
 ("A checked bag is included in the Basic fare.", "A checked bag is not included in the Basic fare.",
  "the fare that comes with a checked bag", "the fare that comes without a checked bag"),
 ("Pets are allowed in the cabin on this route.", "Pets are not allowed in the cabin on this route.",
  "a route where pets may travel in the cabin", "a route where pets may not travel in the cabin"),
 ("Lounge access is included with the Gold ticket.", "Lounge access is not included with the Gold ticket.",
  "the ticket that gives you lounge access", "the ticket that gives you no lounge access"),
 ("Rebooking onto the next flight is free after a delay.", "Rebooking onto the next flight is not free after a delay.",
  "free rebooking after a delayed flight", "paid rebooking after a delayed flight"),
 ("Travel insurance covers cancellation due to illness.", "Travel insurance does not cover cancellation due to illness.",
  "insurance that pays out when you cancel because you are ill", "insurance that does not pay out when you cancel because you are ill"),
 ("A meal is served on this flight.", "No meal is served on this flight.",
  "a flight that serves a meal", "a flight that serves no meal"),
 ("Seat selection is free for all passengers.", "Seat selection is not free for any passenger.",
  "free seat selection", "seat selection that costs extra"),
 ("A yellow fever certificate is required on arrival.", "A yellow fever certificate is not required on arrival.",
  "an arrival rule that requires a yellow fever certificate", "an arrival rule that does not require a yellow fever certificate"),
 ("Changing the travel date incurs a fee.", "Changing the travel date incurs no fee.",
  "a ticket where changing the date costs money", "a ticket where changing the date is free"),
 ("Children under two travel with their own seat.", "Children under two do not travel with their own seat.",
  "infants who get their own seat", "infants who sit on a lap without their own seat"),
]

BEFORE = "This note is part of Meridian's customer guide for travelers who booked through the website. It applies to every itinerary booked after 1 March and it was last reviewed by the fares team in November."
AFTER = "Customers who need help with this can contact the service desk, which is open from 8:00 to 20:00 on every day of the week, and should keep their booking reference ready when they call."
PARAGRAPH = [(f"{BEFORE} {a} {AFTER}", f"{BEFORE} {n} {AFTER}", qa, qn) for a, n, qa, qn in PAIRS]

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)

def score_matrix(name, scorer, PAIRS):
    t0 = time.time(); paired = single = 0; rows = []
    for i, (da, dn, qa, qn) in enumerate(PAIRS):
        s_qa = scorer(qa, [da, dn]); s_qn = scorer(qn, [da, dn])
        ok_a = s_qa[0] > s_qa[1]; ok_n = s_qn[1] > s_qn[0]
        ok_a, ok_n = bool(ok_a), bool(ok_n)
        single += int(ok_a) + int(ok_n); paired += int(ok_a and ok_n)
        rows.append((i, ok_a, ok_n))
        print(f"{name:14s} pair {i + 1:2d}: affirmative query {'right' if ok_a else 'WRONG':5s}  negated query {'right' if ok_n else 'WRONG':5s}", flush=True)
    n = len(PAIRS); lo, hi = wilson(paired, n); slo, shi = wilson(single, 2 * n)
    print(f"{name}: paired {paired}/{n} ({paired / n:.1%}, Wilson {lo:.1%} to {hi:.1%}); single queries {single}/{2 * n} ({single / (2 * n):.1%}, {slo:.1%} to {shi:.1%}); {time.time() - t0:.1f}s\n", flush=True)
    return {"paired": paired, "pairs": n, "paired_wilson": [lo, hi], "single": single, "queries": 2 * n, "single_wilson": [slo, shi], "rows": rows}

res = {}
bi = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
def bi_score(q, docs):
    e = bi.encode(["Represent this sentence for searching relevant passages: " + q] + docs, normalize_embeddings=True)
    return list(e[1:] @ e[0])
ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
ce_score = lambda q, docs: list(ce.predict([(q, d) for d in docs]))
for variant, pairs in (("one sentence", PAIRS), ("paragraph", PARAGRAPH)):
    PAIRS_USED = pairs
    res[f"bge-small bi-encoder, {variant}"] = score_matrix(f"bge {variant[:4]}", bi_score, pairs)
    res[f"ms-marco MiniLM cross-encoder, {variant}"] = score_matrix(f"CE {variant[:4]}", ce_score, pairs)
out = Path("data/results/45_negation_probe"); out.mkdir(parents=True, exist_ok=True)
json.dump({"note": "12 hand-written Meridian pairs; paired accuracy as in NevIR (random = 25%)", "results": res}, open(out / "results.json", "w"), indent=1)
print("saved", out / "results.json")
