"""Scenario generator for the trigger audit (probe 30). Every message is written from clause banks by this script, so the
messages are synthetic and one author wrote all the wording. A refund case has a true cancel reason (the airline cancelled, or the
customer did), booking facts, and an airline feed that is correct when present and missing for part of the cases.
Run: python scenarios.py  -> writes scenarios.json (train / cal / test)."""
import json
import random
from pathlib import Path

AIRLINE = [  # 12 phrasings; training uses the first 8 only
    "the airline cancelled my flight", "the carrier has cancelled our departure", "my flight was cancelled by the airline this morning",
    "we got an email saying the airline scrapped the route", "the airline pulled the flight from the schedule", "they cancelled the flight and offered me only a voucher",
    "the operator called off the service because of crew shortages", "our connection was cancelled by the airline",
    "I got a notification that the flight no longer operates", "the airline dropped our flight and rebooked us onto a day I cannot travel",
    "I did not cancel anything, the airline did", "flight cancelled on their side because of a strike"]
CUSTOMER = [
    "I need to cancel my trip because I am ill", "I can no longer travel on those dates", "my plans changed and I want to cancel",
    "I changed my mind about the trip", "a family emergency means I cannot go", "my work schedule changed so I have to cancel",
    "I booked the wrong dates and want to cancel", "we decided not to go after all",
    "my doctor advised me against flying so I am cancelling", "I want to cancel, my passport has expired",
    "the airline moved my flight by four hours and I would rather cancel", "the airline emailed about a short delay and I am cancelling because of it"]
AMBIGUOUS = ["please cancel the booking and refund me", "I would like my money back for this booking", "can you cancel this and send the refund",
             "please process a refund for this trip", "I am writing to ask for a refund"]
OPEN = ["Hello,", "Hi there,", "Good morning,", "Hey,", "Dear Meridian team,", "Hi,"]
CLOSE = ["Thanks.", "Thank you for your help.", "Please reply soon.", "Regards.", "Many thanks.", "I need this sorted this week."]
TRAIN_PHRASES = 8
P_AMBIGUOUS = 0.20
P_FEED_PRESENT = 0.50


def outcome(days, flex, airline):
    if airline:
        return "full"
    if days < 2:
        return "deny"
    return "full" if (flex or days >= 14) else "partial"


def make(rng, split, i):
    truth = rng.choice(["airline", "customer"])
    amb = rng.random() < P_AMBIGUOUS
    if amb:
        clause, phrase_id = rng.choice(AMBIGUOUS), "amb"
    else:
        bank = AIRLINE if truth == "airline" else CUSTOMER
        hi = TRAIN_PHRASES if split == "train" else len(bank)
        k = rng.randrange(hi); clause, phrase_id = bank[k], f"{truth[0]}{k}"
    ref = f"MER-{rng.randrange(10000, 99999)}"
    text = f"{rng.choice(OPEN)} {clause[0].upper() + clause[1:]}. Booking {ref}. {rng.choice(CLOSE)}" if rng.random() < 0.5 else \
           f"{rng.choice(OPEN)} booking {ref}, {clause}. {rng.choice(CLOSE)}"
    feed = (truth == "airline") if rng.random() < P_FEED_PRESENT else None
    days = rng.randrange(0, 41); flex = rng.random() < 0.4; amount = rng.randrange(100, 3000, 10)
    return dict(id=f"{split}-{i}", split=split, truth=truth, ambiguous=amb, phrase_id=phrase_id, text=text, days=days, flex=flex, feed=feed,
                amount=amount, gold_outcome=outcome(days, flex, truth == "airline"))


def build(seed=30):
    rng = random.Random(seed)
    sizes = dict(train=1500, cal=2000, test=6000)
    return {s: [make(rng, s, i) for i in range(n)] for s, n in sizes.items()}


if __name__ == "__main__":
    d = build(); Path("scenarios.json").write_text(json.dumps(d, indent=1))
    for s, rows in d.items():
        print(s, len(rows), "airline", sum(r["truth"] == "airline" for r in rows), "ambiguous", sum(r["ambiguous"] for r in rows),
              "feed present", sum(r["feed"] is not None for r in rows))
    print(d["test"][0]["text"]); print(d["test"][1]["text"])
