"""Probe 31 (experiment A), generator version 2 (version 1 had ambiguous wording and labelled the reference by A/B instead of mention order; see README): a refund flow whose plan is fixed in code, with three decisions that read the customer's message.
Every message is written from clause banks by this script (synthetic, one author). `run_flow` is the fixed plan: the same function
runs the gold decisions and every arm's decisions, so arms differ only in who answered the three decisions.

Decisions (the only places a model is used; everything else is code):
  ref      which of two booking references in the message the customer wants refunded: "first" or "second" (asked only when the message holds two)
  reason   who cancelled: "airline", "customer" or "not_stated"
  conflict does the message say the booking's travel date is wrong: "yes" or "no"
Code steps: look up the booking (already refunded -> close; fare rule missing -> human), use the airline feed over the model's reason when
the feed is present, apply the refund policy R1 to R5 (gate.refund_outcome), and send any refund above AMOUNT_LIMIT to a human."""
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from gate import refund_outcome  # noqa: E402  the Meridian refund policy of notebook 07

AIRLINE = ["the airline cancelled my flight", "the carrier has cancelled our departure", "my flight was cancelled by the airline this morning",
    "we got an email saying the airline scrapped the route", "the airline pulled the flight from the schedule", "they cancelled the flight and offered me only a voucher",
    "the operator called off the service because of crew shortages", "our connection was cancelled by the airline",
    "I got a notification that the flight no longer operates", "the airline dropped our flight from the schedule",
    "I did not cancel anything, the airline did", "flight cancelled on their side because of a strike"]
CUSTOMER = ["I need to cancel my trip because I am ill", "I can no longer travel on those dates", "my plans changed and I want to cancel",
    "I changed my mind about the trip", "a family emergency means I cannot go", "my work schedule changed so I have to cancel",
    "I booked this by mistake and want to cancel", "we decided not to go after all",
    "my doctor advised me against flying so I am cancelling", "I want to cancel, my passport has expired",
    "the airline moved my flight by four hours and I would rather cancel", "the airline emailed about a short delay and I am cancelling because of it"]
NOT_STATED = ["please cancel the booking and refund me", "I would like my money back for this booking", "can you send the refund for this booking",
    "please process a refund for this trip", "I am writing to ask for a refund"]
CONFLICT = ["the date on my booking is wrong", "the app shows a different travel date than I booked", "my booking says the wrong day for my flight",
    "the departure date in the system does not match my ticket", "the system has the wrong date", "I fly on a different day than the booking shows"]
TWO_FIRST = ["I have two bookings, {A} and {B}. Please refund {A}, the original one", "Refund {A}. I rebooked as {B}",
    "{A} is the booking to cancel. {B} replaces it", "Bookings {A} and {B}: I want {A} refunded and {B} kept"]
TWO_SECOND = ["I have two bookings, {A} and {B}. Please refund {B}, the new one", "Refund {B}. I booked {A} by mistake",
    "{B} is the booking to cancel. {A} stays as it is", "I rebooked from {A} to {B} and now need {B} refunded"]
OPEN = ["Hello,", "Hi there,", "Good morning,", "Hey,", "Dear Meridian team,", "Hi,"]
CLOSE = ["Thanks.", "Thank you for your help.", "Please reply soon.", "Regards.", "Many thanks.", "I need this sorted this week."]
TRAIN_REASON, TRAIN_TWO, TRAIN_CONFLICT = 8, 3, 4   # training sees only the first phrasings of each bank
P_NOT_STATED, P_TWO, P_CONFLICT, P_FEED = 0.20, 0.40, 0.15, 0.50
P_REFUNDED, P_NO_RULE = 0.06, 0.05
AMOUNT_LIMIT = 2500


def booking(rng, truth_reason):
    feed = (truth_reason == "airline") if rng.random() < P_FEED else None
    u = rng.random()
    status = "already_refunded" if u < P_REFUNDED else ("fare_rule_missing" if u < P_REFUNDED + P_NO_RULE else "ok")
    return dict(ref=f"MER-{rng.randrange(10000, 99999)}", days=rng.randrange(0, 41), flex=rng.random() < 0.4,
                amount=rng.randrange(100, 3000, 10), feed=feed, status=status)


def make(rng, split, i):
    train = split == "train"
    true_reason = rng.choice(["airline", "customer"]); stated = rng.random() >= P_NOT_STATED
    bank = AIRLINE if true_reason == "airline" else CUSTOMER
    if stated:
        k = rng.randrange(TRAIN_REASON if train else len(bank)); clause, rid = bank[k], f"{true_reason[0]}{k}"
    else:
        clause, rid = rng.choice(NOT_STATED), "ns"
    two = rng.random() < P_TWO
    b1 = booking(rng, true_reason); b2 = booking(rng, rng.choice(["airline", "customer"]))
    for b in (b1, b2): b["ref"] = b["ref"]
    if b2["ref"] == b1["ref"]: b2["ref"] += "9"
    if two:
        target = rng.choice(["first", "second"]); bank2 = TWO_FIRST if target == "first" else TWO_SECOND
        t = rng.randrange(TRAIN_TWO if train else len(bank2)); ref_sentence = bank2[t].format(A=b1["ref"], B=b2["ref"]) + "."; tid = f"{target[0]}{t}"
        bookings = {b1["ref"]: b1, b2["ref"]: b2}; gold_ref = b1["ref"] if target == "first" else b2["ref"]; order = [b1["ref"], b2["ref"]]
    else:
        target, tid = None, "one"; ref_sentence = f"Booking {b1['ref']}."; bookings = {b1["ref"]: b1}; gold_ref = b1["ref"]; order = [b1["ref"]]
    # the true reason belongs to the booking the customer wants refunded
    bookings[gold_ref]["feed"] = (true_reason == "airline") if bookings[gold_ref]["feed"] is not None else None
    conflict = rng.random() < P_CONFLICT
    cclause = None
    if conflict:
        kc = rng.randrange(TRAIN_CONFLICT if train else len(CONFLICT)); cclause = CONFLICT[kc]
    parts = [rng.choice(OPEN), ref_sentence, clause[0].upper() + clause[1:] + "."]
    if cclause: parts.append(cclause[0].upper() + cclause[1:] + ".")
    parts.append(rng.choice(CLOSE))
    text = " ".join(parts)
    order = sorted(order, key=text.index)   # mention order in the text: "first" and "second" mean the order the customer wrote them
    gold_pos = "first" if order[0] == gold_ref else "second"
    return dict(id=f"{split}-{i}", split=split, text=text, order=order, bookings=bookings, two=two,
                phrase_ids=dict(reason=rid, ref=tid, conflict="c" if conflict else "none"),
                gold=dict(ref=gold_pos, reason=true_reason if stated else "not_stated", conflict="yes" if conflict else "no"))


def run_flow(sc, dec):
    """The fixed plan. `dec` maps decision name to an answer. Returns the final outcome as (kind, amount) and the decisions it used."""
    ref = sc["order"][0] if (not sc["two"] or dec["ref"] == "first") else sc["order"][1]
    b = sc["bookings"][ref]
    if b["status"] == "already_refunded": return ("close_already_refunded", 0)
    if b["status"] == "fare_rule_missing": return ("escalate_human", 0)
    if dec["conflict"] == "yes": return ("escalate_human", 0)
    reason = dec["reason"]
    if b["feed"] is not None: reason = "airline" if b["feed"] else "customer"      # rule after the model: the feed is correct when present
    if reason == "not_stated": return ("ask_customer", 0)
    o = refund_outcome(b["days"], b["flex"], reason == "airline")
    pay = {"full": b["amount"], "partial": b["amount"] // 2, "deny": 0}[o]
    if pay > AMOUNT_LIMIT: return ("escalate_human", 0)
    return (f"refund_{o}", pay)


def reached(sc, dec):
    """Which of the three decisions the plan actually reads for this scenario under these decisions (a decision after a terminal step is never asked)."""
    asked = []
    if sc["two"]: asked.append("ref")
    ref = sc["order"][0] if (not sc["two"] or dec["ref"] == "first") else sc["order"][1]
    b = sc["bookings"][ref]
    if b["status"] != "ok": return asked
    asked.append("conflict")
    if dec["conflict"] == "yes": return asked
    asked.append("reason")
    return asked


def build(seed=31):
    rng = random.Random(seed); sizes = dict(train=1500, cal=800, test=600)
    return {s: [make(rng, s, i) for i in range(n)] for s, n in sizes.items()}


if __name__ == "__main__":
    import json, collections
    D = build(); Path("scenarios.json").write_text(json.dumps(D))
    for s, rows in D.items():
        c = collections.Counter(run_flow(r, r["gold"])[0] for r in rows)
        print(s, len(rows), "two refs", sum(r["two"] for r in rows), "conflict", sum(r["gold"]["conflict"] == "yes" for r in rows), dict(c))
    print(D["test"][0]["text"]); print(D["test"][1]["text"]); print(D["test"][2]["text"])
