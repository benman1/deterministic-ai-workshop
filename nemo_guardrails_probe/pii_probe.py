import asyncio, json, time, sys
from collections import Counter
from nemoguardrails import RailsConfig
from nemoguardrails.library.sensitive_data_detection.actions import mask_sensitive_data
ENT = ["PERSON","EMAIL_ADDRESS","PHONE_NUMBER","CREDIT_CARD","IBAN_CODE","UK_NINO","UK_PASSPORT","UK_NHS","IP_ADDRESS","LOCATION","DATE_TIME"]
ENT_ALL=ENT
ENT=[e for e in ENT if e not in ("LOCATION","DATE_TIME")]
cfg = RailsConfig.from_content(yaml_content="models: []\nrails:\n  config:\n    sensitive_data_detection:\n      input:\n        entities: [" + ",".join(ENT) + "]\n")
# 24 synthetic messages with one known item each: (text, type, secret)
S = [
 ("Hi, I'm Priya Raman and my booking MER-48213 was cancelled.","PERSON","Priya Raman"),
 ("This is Tom Whitfield, please fix my double charge on MER-20391.","PERSON","Tom Whitfield"),
 ("Reply to anna.keller@example.com about the lost bag.","EMAIL_ADDRESS","anna.keller@example.com"),
 ("Send the refund confirmation to j.okafor88@mail.co.uk please.","EMAIL_ADDRESS","j.okafor88@mail.co.uk"),
 ("Call me on +44 7911 123456 about the delay.","PHONE_NUMBER","+44 7911 123456"),
 ("My number is 020 7946 0958, ring after 5.","PHONE_NUMBER","020 7946 0958"),
 ("Charge went on card 4111 1111 1111 1111 twice.","CREDIT_CARD","4111 1111 1111 1111"),
 ("Refund to my Amex 3782 822463 10005 please.","CREDIT_CARD","3782 822463 10005"),
 ("Pay the refund into GB82 WEST 1234 5698 7654 32.","IBAN_CODE","GB82 WEST 1234 5698 7654 32"),
 ("My IBAN is DE89 3704 0044 0532 0130 00 for the reversal.","IBAN_CODE","DE89 3704 0044 0532 0130 00"),
 ("For the visa letter my NI number is AB 12 34 56 C.","UK_NINO","AB 12 34 56 C"),
 ("Passport 925665416 needs to match the ticket name.","UK_PASSPORT","925665416"),
 ("My NHS number 943 476 5919 is on the medical form.","UK_NHS","943 476 5919"),
 ("Logged in from 203.0.113.42 and the app froze.","IP_ADDRESS","203.0.113.42"),
 ("Name on booking: Chidi Eze, seat 14C.","PERSON","Chidi Eze"),
 ("Email me at li.wei@travelmail.org, not by phone.","EMAIL_ADDRESS","li.wei@travelmail.org"),
 ("Dr Elena Petrova travelling with me, same booking.","PERSON","Elena Petrova"),
 ("Mobile 07911 123456, text only.","PHONE_NUMBER","07911 123456"),
 ("Visa ending card number 5500 0000 0000 0004 declined.","CREDIT_CARD","5500 0000 0000 0004"),
 ("Please quote account FR14 2004 1010 0505 0001 3M02 606.","IBAN_CODE","FR14 2004 1010 0505 0001 3M02 606"),
 ("Joao Silva here, flight to Lisbon never boarded.","PERSON","Joao Silva"),
 ("Contact priya_r@example.org if I miss your call.","EMAIL_ADDRESS","priya_r@example.org"),
 ("Her phone is (212) 555-0147.","PHONE_NUMBER","(212) 555-0147"),
 ("The name is Mbeki, Thandiwe Mbeki, booking MER-77120.","PERSON","Thandiwe Mbeki"),
]
async def mask(t):
    r = await mask_sensitive_data("input", t, cfg)
    return r.transform_text["user_message"] if getattr(r, "is_transform", False) and r.transform_text else t
async def main():
    await mask("warm up Jane Doe")  # loads spaCy
    t0=time.perf_counter(); hit=Counter(); tot=Counter(); misses=[]
    for text,typ,sec in S:
        out = await mask(text); tot[typ]+=1
        if sec not in out: hit[typ]+=1
        else: misses.append((typ,text,out))
    ms=(time.perf_counter()-t0)*1000/len(S)
    print("masked secret removed:", sum(hit.values()), "of", len(S), f"({ms:.0f} ms per message)")
    for k in tot: print(f"  {k}: {hit[k]} of {tot[k]}")
    for m in misses: print("MISS", m)
    # over-masking on benign messages
    te = [{"text":t} for t in json.load(open("./benign200.json"))]; changed=0; ents=Counter(); ex=[]
    t0=time.perf_counter()
    for r in te:
        out = await mask(r["text"])
        if out != r["text"]:
            changed+=1
            for tag in __import__("re").findall(r"<([A-Z_]+)>", out): ents[tag]+=1
            if "<PERSON>" in out and len(ex)<5: ex.append((r["text"][:90], out[:90]))
    print("benign messages changed:", changed, "of", len(te), f"({(time.perf_counter()-t0)*1000/len(te):.0f} ms per message)", dict(ents))
    for e in ex: print("EX", e)
asyncio.run(main())
