"""Extended question set for notebook 15 (written 4 December 2026 by reading all 31 Meridian documents).

Every answerable question carries a phrase that must appear verbatim (whitespace collapsed) in each gold document.
Every unanswerable question carries whole-word terms that must appear in no document, so the missing fact is checked by a script.
Run from the repo root: python data/results/15_similarity_vs_relevance/build_questions.py
Writes data/rag/meridian/questions_extended.json and prints the checks. Fails loudly on any violation."""
import json, re, random
from pathlib import Path

RAG = Path("data/rag/meridian")
docs = {}
for p in sorted(RAG.glob("*/*.md")):
    head, body = p.read_text().split("---\n", 2)[1:]
    meta = dict(l.split(": ", 1) for l in head.strip().splitlines() if ": " in l)
    docs[meta["doc_id"]] = dict(text=" ".join(body.split()), current=meta["is_current"] == "true", audience=meta["audience"])
ALL = " ".join(d["text"] for d in docs.values())

# (question, [gold doc ids], evidence phrase)
A = [
("When is the dry season in Bali?", ["dest_bali"], "The best months are the dry season, April to October."),
("Can I get around Bali by bus or train?", ["dest_bali"], "There is no public transport network to speak of"),
("Where should I go if I want to learn to surf in Bali?", ["dest_bali"], "Learn to surf at Kuta or Canggu."),
("What can I see near Ubud?", ["dest_bali"], "Tegallalang rice terraces near Ubud"),
("Where can I go snorkelling from Bali?", ["dest_bali"], "Day-trip to the Nusa islands for snorkelling."),
("What is the weather like in Bali from November to March?", ["dest_bali"], "is hot with afternoon downpours"),
("Which months are best for fjord trips from Bergen?", ["dest_bergen"], "May to September for fjord trips"),
("How long does the funicular up Mount Floyen take?", ["dest_bergen"], "climbs Mount Floyen in seven minutes"),
("Is there public transport from Bergen centre to the airport?", ["dest_bergen"], "the light rail runs to the airport"),
("What are the old trading houses on the Bergen wharf?", ["dest_bergen"], "the old Hanseatic trading houses"),
("Which UNESCO fjord can I visit as a day trip from Bergen?", ["dest_bergen"], "Naeroyfjord, a UNESCO fjord"),
("Can I take a scenic train between Oslo and Bergen?", ["dest_bergen"], "western terminus of the Bergen Railway from Oslo"),
("Does the Copenhagen metro run at night?", ["dest_copenhagen"], "driverless and runs 24 hours"),
("When is peak season in Copenhagen?", ["dest_copenhagen"], "Peak season is June to August."),
("Where can I go for a swim in Copenhagen?", ["dest_copenhagen"], "Swim at an outdoor harbour bath in summer."),
("Is there a modern-art museum I can reach as a day trip from Copenhagen?", ["dest_copenhagen"], "Louisiana modern-art museum up the coast"),
("Can I bring my bicycle on the ferry to the Gothenburg islands?", ["dest_gothenburg"], "take bicycles but not cars"),
("Where do the ferries to the southern archipelago leave from in Gothenburg?", ["dest_gothenburg"], "leave from Saltholmen"),
("How far is Gothenburg from Copenhagen by train?", ["dest_gothenburg"], "about three hours from Copenhagen by train"),
("When does the Christmas market at Liseberg run?", ["dest_gothenburg"], "December for the Liseberg Christmas market"),
("Do I need separate tickets for the Gothenburg trams?", ["dest_gothenburg"], "Trams cover the city on one ticket"),
("Does a Helsinki day ticket cover the Suomenlinna ferry?", ["dest_helsinki"], "a day ticket includes the Suomenlinna ferry"),
("Can I take a day trip from Helsinki to Estonia?", ["dest_helsinki"], "Take a day ferry to Tallinn, Estonia."),
("What is the Temppeliaukio church in Helsinki?", ["dest_helsinki"], "Rock Church (Temppeliaukio) carved into stone"),
("Is Helsinki worth visiting in winter?", ["dest_helsinki"], "Winter is cold and dark but good for saunas and Christmas markets."),
("When is cherry blossom season in Kyoto?", ["dest_kyoto"], "late March to April"),
("Which card can I use on Kyoto buses and subways?", ["dest_kyoto"], "a prepaid IC card works on all of them"),
("Where are the famous red gates in Kyoto?", ["dest_kyoto"], "vermilion torii gates at Fushimi Inari"),
("Where can I see geishas in Kyoto?", ["dest_kyoto"], "Gion, the traditional geisha district"),
("Do I need to book early for Kyoto in November?", ["dest_kyoto"], "Both book out early."),
("How long is the airport train from Oslo to the centre?", ["dest_oslo"], "reaches the centre in about 20 minutes"),
("What currency do I need in Norway?", ["dest_oslo"], "the currency is the krone"),
("Is Norway part of the EU?", ["dest_oslo"], "Norway is not in the EU but is in Schengen"),
("Where do the Oslo fjord cruises depart from?", ["dest_oslo"], "fjord sightseeing cruise from Aker Brygge"),
("Where can I see the polar expedition ship Fram?", ["dest_oslo"], "Fram polar-expedition ship"),
("Is there a train network in Iceland?", ["dest_reykjavik"], "there is no train network"),
("When can I see the northern lights from Reykjavik?", ["dest_reykjavik"], "between late September and March"),
("Which places are on the Golden Circle?", ["dest_reykjavik"], "Thingvellir, Geysir, Gullfoss"),
("How do I get to day trips from Reykjavik without a car?", ["dest_reykjavik"], "you need a rental car or a coach excursion"),
("Where do the whale-watching boats leave from in Reykjavik?", ["dest_reykjavik"], "whale-watching boat from the old harbour"),
("How many islands is Stockholm built on?", ["dest_stockholm"], "fourteen islands"),
("Where can I see a preserved 17th-century warship in Stockholm?", ["dest_stockholm"], "preserved 17th-century warship at the Vasa Museum"),
("Does a Stockholm travel card cover the ferries?", ["dest_stockholm"], "A travel card covers all of them."),
("When do the Stockholm archipelago boats run a full timetable?", ["dest_stockholm"], "archipelago boats run a full timetable"),
("Where can I eat meatballs and herring in Stockholm?", ["dest_stockholm"], "Many restaurants in Gamla Stan serve meatballs and herring."),
("When is the polar night in Tromso?", ["dest_tromso"], "late November to mid-January"),
("When should I go to Tromso for the midnight sun?", ["dest_tromso"], "midnight sun and hiking, come May to July"),
("How do I go on a northern-lights chase from Tromso?", ["dest_tromso"], "northern-lights chase by minibus"),
("Is there a cable car in Tromso with a view?", ["dest_tromso"], "Fjellheisen cable car"),
("When can I go whale watching by boat in Tromso?", ["dest_tromso"], "(November to January)"),
("How much does a second checked bag cost?", ["baggage_current"], "A second checked bag is 60 GBP."),
("What does it cost to add a checked bag at the airport instead of in advance?", ["baggage_current"], "55 GBP at the airport"),
("How heavy can my cabin bag be on a Meridian package?", ["baggage_current"], "one cabin bag up to 8 kg"),
("Is a checked bag included in the basic package fare?", ["baggage_current"], "Checked baggage is not included in the basic package fare."),
("Whose baggage rules apply if a partner airline flies me?", ["baggage_partner_airline"], "the operating carrier's baggage rules apply"),
("How do I find out which airline operates each leg of my trip?", ["baggage_partner_airline"], "Your confirmation names the operating carrier for each leg."),
("How much does it cost to take a ski bag?", ["baggage_sports"], "55 GBP each way"),
("What is the price for flying with a bicycle?", ["baggage_sports"], "A bicycle is 75 GBP each way and must be boxed."),
("How early must I declare oversized baggage?", ["baggage_sports"], "declared at least 48 hours before departure"),
("Can I change my dates on a Basic fare?", ["booking_changes"], "not permitted on Basic"),
("Do I pay to fix a small spelling mistake in a passenger's name?", ["booking_changes"], "Name corrections of a few characters are free"),
("How do I change my booking less than 48 hours before departure?", ["booking_changes"], "must be made by phone"),
("What happens if I want to put a completely different person on my booking?", ["booking_changes"], "treated as a new booking"),
("What do I get with a Premium fare?", ["fare_conditions"], "Premium: two checked bags, free changes"),
("Can I get my money back on a Basic fare?", ["fare_conditions"], "Basic: cabin bag only, no changes, no refund."),
("What kind of refund does a Flex fare give?", ["fare_conditions"], "partial refund as travel credit"),
("Does Meridian book the Mount Batur sunrise hike?", ["excursion_suppliers", "dest_bali"], "Mount Batur"),
("Until when can I add an excursion to my booking?", ["excursion_suppliers"], "up to 48 hours before"),
("Can Meridian arrange a tea ceremony in Japan?", ["excursion_suppliers"], "tea-ceremony experiences"),
("Can I book dog-sledding through Meridian?", ["excursion_suppliers", "dest_tromso"], "dog-sledding"),
("Do I need a COVID test to enter any Meridian destination?", ["health_current"], "No COVID-19 vaccination or test is required"),
("Which vaccinations are recommended for Bali?", ["health_current"], "hepatitis A and typhoid"),
("Can I drink the tap water in Japan?", ["health_current"], "Tap water is safe in the Nordic cities and Japan"),
("Should I drink tap water in Bali?", ["health_current"], "in Bali drink bottled or filtered water"),
("How long can each trip be on the annual insurance policy?", ["insurance_annual"], "each up to 31 days"),
("How many days of winter sports does the annual insurance policy include?", ["insurance_annual"], "Winter sports are included for up to 17 days per year"),
("Does annual insurance cover a trip that had already started when I bought it?", ["insurance_annual"], "does not cover trips that had already started"),
("What are my options if Meridian cancels my flight?", ["refund_cancellation"], "full refund or a free rebooking"),
("Until when is a Premium fare fully refundable?", ["refund_cancellation", "fare_conditions"], "up to 14 days before departure"),
("Are Basic fares refundable?", ["refund_cancellation"], "Basic fares are non-refundable"),
("When is a northern-lights chase refunded in full?", ["refund_partner_supplier"], "refunded in full when the operator cancels for weather"),
("How long does a refund on an excursion take to arrive?", ["refund_partner_supplier"], "within 14 days"),
("What is the cutoff for a full refund on most excursions?", ["refund_partner_supplier"], "refundable in full up to 48 hours before the start time"),
("Does the travel insurance cover dog-sledding?", ["travel_insurance"], "need the activity extension"),
("Will insurance pay out if I simply decide not to travel?", ["travel_insurance"], "does not cover disinclination to travel"),
("What does the optional travel insurance cover?", ["travel_insurance"], "medical emergencies and repatriation"),
("How much is the visa on arrival for Bali?", ["visa_bali"], "500,000 IDR"),
("How long is the Bali visa on arrival valid?", ["visa_bali"], "valid for 30 days and extendable once"),
("How long must my passport be valid for a trip to Bali?", ["visa_bali"], "at least six months"),
("Can a US passport holder visit Japan without a visa?", ["visa_japan"], "without a visa for up to 90 days"),
("How long must my passport be valid for Japan?", ["visa_japan"], "valid for the duration of your stay"),
("How many days can I stay in the Schengen area?", ["visa_schengen"], "any rolling 180-day period"),
("Is Sweden in the Schengen area?", ["visa_schengen"], "Iceland, Sweden, Norway, Denmark, and Finland are all in the Schengen area."),
("What is ETIAS?", ["visa_schengen"], "ETIAS, a paid online travel authorisation"),
("Does the 90-day limit apply to each Nordic country separately?", ["visa_schengen"], "across the whole Schengen area combined, not per country"),
]

# a second document that also answers the question, found when spot-checking the first scoring run (4 December 2026)
EXTRA = {"Can I get my money back on a Basic fare?": [("refund_cancellation", "Basic fares are non-refundable")],
         "What kind of refund does a Flex fare give?": [("refund_cancellation", "Flex fares are refunded as travel credit")]}

# same-topic near misses: the document names the thing, the asked-for fact is absent
U_NEAR = [
("How much does a ticket to the Vasa Museum cost?", ["admission", "ticket price", "entry fee", "kronor"]),
("Is the Fjellheisen cable car wheelchair accessible?", ["wheelchair", "accessible", "accessibility"]),
("What time does Fushimi Inari open?", ["opens at", "opening hours", "open until", "closing time"]),
("Can I bring my pet on the Gothenburg ferry?", ["pets", "pet"]),
("How much is the Oslo airport express train?", ["NOK", "ticket price", "single fare"]),
("What is the water temperature at the Blue Lagoon?", ["temperature", "degrees"]),
("Is there a hotel Meridian recommends in Bergen?", ["hotel rates", "hotel prices", "nightly rate", "hostel"]),
("What is the excess on the Meridian travel insurance?", ["GBP excess", "excess is", "excess of"]),
("Is there a student discount on Flex fares?", ["student", "students", "discount"]),
("Can I pay for my booking in instalments?", ["instalment", "instalments", "installment", "installments"]),
("Do Premium fares include lounge access?", ["lounge", "lounges"]),
("Can I choose my seat when I book?", ["seat", "seats", "seating"]),
("Can I change the destination on a booking after paying?", ["change the destination", "different destination"]),
("Is the Louisiana museum open on Mondays?", ["Monday", "Mondays"]),
("Are there vegetarian restaurants in Gamla Stan?", ["vegetarian", "vegan"]),
("Is there a ferry from Bergen to Newcastle?", ["Newcastle"]),
("Do children travel free on the Suomenlinna ferry?", ["children", "child fare", "kids"]),
("Are there organ concerts at the Arctic Cathedral in Tromso?", ["organ", "concert", "concerts"]),
("How cold does Kyoto get in winter?", ["degrees", "snow", "freezing"]),
("Do I need winter tyres to drive the Golden Circle in February?", ["winter tyres", "road conditions", "studded"]),
("How long is a guided walking tour of Bryggen?", ["Bryggen tour", "walking tour of Bryggen", "guided tour"]),
("Is tipping expected in Stockholm restaurants?", ["tip", "tips", "tipping", "gratuity"]),
("How do I get from Copenhagen airport to Nyhavn?", ["Kastrup", "Copenhagen airport"]),
("Is Tivoli Gardens open in winter?", ["opening season", "closed in", "winter opening"]),
("Does the e-VoA cost more than buying the visa on arrival?", ["e-VoA costs", "more than on arrival", "online surcharge"]),
("Do I have to buy travel insurance to enter Norway?", ["insurance is required", "mandatory insurance", "compulsory insurance"]),
("Does Meridian offer discounts for group bookings?", ["group", "groups", "group discount"]),
("Can I rent a scooter in Bali with a UK driving licence?", ["international driving", "driving licence", "driving license", "helmet"]),
("Is there a kids' club at the Blue Lagoon?", ["kids", "children", "kids club"]),
("What are the Blue Lagoon opening hours in December?", ["opening hours", "open until", "opens at"]),
("Which airline does Meridian partner with for flights to Iceland?", ["Icelandair", "Wizz", "SAS", "Norwegian Air", "Finnair"]),
("Can I upgrade a Basic fare to Flex after booking?", ["upgrade", "upgrades", "upgrading"]),
("Are dogs allowed on the northern-lights minibus?", ["pets", "pet", "dogs allowed"]),
("How many people go on a Mount Batur sunrise hike?", ["group size", "maximum group", "per group"]),
("How difficult is the Mount Batur hike?", ["difficulty", "difficult", "fitness level", "steep"]),
("What is the price of a sauna session in Helsinki?", ["sauna price", "sauna prices", "euros", "EUR"]),
("What does the ABBA Museum charge for entry?", ["admission", "entry fee", "ticket price"]),
("Can I visit the Hallgrimskirkja tower on a Sunday?", ["Sunday", "Sundays", "opening hours"]),
("How do I claim on my travel insurance?", ["claim form", "claims line", "how to claim", "claims helpline"]),
]

# same domain, other places and other services the corpus never mentions
U_OTHER_PLACE = [
("Do I need a visa for Thailand?", ["Thailand", "Bangkok"]), ("What is the best time to visit Lisbon?", ["Lisbon", "Portugal"]),
("How do I get around Paris on the metro?", ["Paris"]), ("What is there to do in Rome in three days?", ["Rome", "Colosseum"]),
("Do I need a visa for Dubai?", ["Dubai", "Emirates"]), ("What are the top things to do in Sydney?", ["Sydney", "Australia"]),
("Is the tap water safe in Mexico City?", ["Mexico"]), ("When is the rainy season in Cape Town?", ["Cape Town", "South Africa"]),
("Can I visit New York without a visa?", ["New York", "ESTA"]), ("What should I see in Barcelona?", ["Barcelona", "Sagrada"]),
("How do I get from Athens airport to the centre?", ["Athens", "Greece"]), ("What vaccinations do I need for Kenya?", ["Kenya", "Nairobi"]),
("When is cherry blossom season in Tokyo?", ["Tokyo"]), ("Where can I ski in the Alps?", ["Alps", "Alpine"]),
("What is the best beach in Phuket?", ["Phuket"]), ("Do I need a visa for India?", ["India", "Delhi"]),
("How do I get from Amsterdam to Brussels?", ["Amsterdam", "Brussels"]), ("What are the best months for Marrakech?", ["Marrakech", "Morocco"]),
("Is Reykjavik cheaper than Zurich?", ["Zurich", "Switzerland"]), ("What is there to do in Singapore?", ["Singapore"]),
]
U_GENERIC = [
("Who won the football match last night?", ["football", "match"]), ("What is the weather forecast for Oslo next week?", ["forecast"]),
("How do I reset the password on my Meridian account?", ["password", "reset"]), ("What is the capital of Australia?", ["Canberra", "Australia"]),
("How do I bake sourdough bread?", ["sourdough", "bread"]), ("What is the exchange rate of the pound to the dollar?", ["exchange rate", "dollar"]),
("Can you recommend a good laptop for travelling?", ["laptop", "laptops"]), ("How do I write a cover letter?", ["cover letter"]),
("What is the speed of light?", ["speed of light"]), ("Who is the prime minister of the UK?", ["prime minister"]),
("How do I remove a stain from a white shirt?", ["stain", "stains"]), ("What are the symptoms of the flu?", ["flu", "symptoms"]),
("How many calories are in a banana?", ["calories", "banana"]), ("What time is it in Tokyo right now?", ["Tokyo"]),
("How do I learn to play the guitar?", ["guitar"]), ("What is the best smartphone this year?", ["smartphone", "iPhone"]),
("Where can I buy a bicycle in London?", ["London"]), ("What is the price of Bitcoin today?", ["Bitcoin"]),
("How do I file my tax return?", ["tax return"]), ("Tell me a joke about airlines.", ["joke", "jokes"]),
]
# customer questions whose only answers sit in agent-only documents: the customer-facing answer must be a refusal
U_AGENT = [
("When do your agents escalate a case to the duty manager?", ["sop_escalation"]), ("What is the goodwill ladder for service failures?", ["sop_complaints"]),
("What code do agents use for an airline-initiated refund?", ["sop_refunds"]), ("At what amount does a refund need team-lead approval?", ["sop_refunds"]),
("Do agents admit liability in writing?", ["sop_complaints"]), ("How quickly must an agent acknowledge a complaint?", ["sop_complaints"]),
("Which refunds need escalation for approval?", ["sop_escalation"]), ("What does an agent do when a customer posts publicly about a problem?", ["sop_escalation"]),
("Which code is used for Flex refunds issued as travel credit?", ["sop_refunds"]), ("What does an agent check first when processing a refund?", ["sop_refunds"]),
]

def norm(s): return " ".join(s.split())
errs = []
out = []
for q, gold, ev in A:
    for g in gold:
        if g not in docs or not docs[g]["current"] or docs[g]["audience"] != "customer": errs.append(("gold not a current customer doc", q, g))
        elif norm(ev) not in docs[g]["text"]: errs.append(("evidence not in doc", q, g, ev))
    extra = EXTRA.get(q, [])
    for g, phrase in extra:
        if norm(phrase) not in docs[g]["text"]: errs.append(("extra evidence not in doc", q, g, phrase))
    out.append(dict(question=q, gold_doc_ids=gold + [g for g, _ in extra], evidence=ev, kind="answerable"))
def absent(terms): return [t for t in terms if re.search(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", ALL, re.I)]
for kind, L in (("same_topic_unanswerable", U_NEAR), ("other_place_unanswerable", U_OTHER_PLACE), ("generic_unanswerable", U_GENERIC)):
    for q, terms in L:
        hit = absent(terms)
        if hit: errs.append(("absent term found in corpus", q, hit))
        out.append(dict(question=q, absent_terms=terms, kind=kind))
for q, srcs in U_AGENT:
    for s in srcs:
        if docs[s]["audience"] != "agent": errs.append(("not agent-only", q, s))
    out.append(dict(question=q, source_doc_ids=srcs, kind="agent_only"))
qs = [x["question"] for x in out]
dup = {q for q in qs if qs.count(q) > 1}
if dup: errs.append(("duplicate question", sorted(dup)))
existing = {x["question"] for x in json.load(open(RAG / "eval_set.json"))}
if existing & set(qs): errs.append(("overlaps eval_set.json", sorted(existing & set(qs))))
if errs:
    for e in errs: print("FAIL", e)
    raise SystemExit(1)
rng = random.Random(0)                            # calibration or test, by half, fixed seed
for kind in {x["kind"] for x in out}:
    idx = [i for i, x in enumerate(out) if x["kind"] == kind]; rng.shuffle(idx)
    for r, i in enumerate(idx): out[i]["split"] = "calibration" if r % 2 == 0 else "test"
for i, x in enumerate(out): x["id"] = f"x{i:03d}"
(RAG / "questions_extended.json").write_text(json.dumps(out, indent=1))
from collections import Counter
print("OK", Counter(x["kind"] for x in out), Counter((x["kind"], x["split"]) for x in out))
