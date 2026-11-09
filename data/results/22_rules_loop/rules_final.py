"""Rules final: revision 2, after round_2.json. The last revision the protocol allows.

Written from the training split plus the calibration misfires and non-firings that `loop.py --show`
listed for rules_v2.py (texts and labels), and the training-split misfires of the same file. No test
row was read. Changes against v2:
  - cancellation_request: bare `cancel` is dropped. It fired on non-native "is cancel by the airline"
    and on hedges ("I might just cancel", "maybe I must cancel"). The group now needs a request
    ("please cancel", "need to cancel", "cancel my X", "cancel fee") and skips the hedge words in HEDGE.
  - rebooking_request: `name is` is dropped (it matched "my name is Ines"); the same hedge words apply.
  - service_complaint: `recorded`, `on file`, `unacceptable` and "write ... about" are dropped (each
    matched messages from other routes); "log it", "a note on this" and "want ... logged" are added.
  - payment_dispute: a bare "currency" is dropped (a visa message about declaring cash matched it);
    "charged in pounds", "pounds not euros" and "on my statement" are added.
  - refund_claim: "money back for the <part>", "<part> refunded" and "never run" are added.
  - visa_entry_question: a bare `paperwork` is dropped (a vendor message matched it), and a bare
    `transit` is dropped (it matched "damaged in transit"); layover and transit visa are added.
  - rebooking_request: "same day" alone is dropped (it matched "charged twice same day").
  - out_of_scope: press and statistics wording is added.

KEEP is the list of groups kept by the protocol's keep rule. It is copied from round_3.json after
`loop.py` scores this file once more (protocol.md step 4); nothing else in this file changes after that.
"""

# Words just before a verb that make it a maybe, not a request: "might just cancel", "wouldn't even move us".
HEDGE = r"(?<!may )(?<!might )(?<!maybe )(?<!will )(?<!'ll )(?<!must )(?<!can )(?<!even )(?<!if )"

RULES = {
    "baggage_claim": [
        r"\b(suitcase|luggage|baggage|pushchair|stroller|golf bag|garment bag|hiking pack|hard case|violin case)\b",
        r"\b(my|the|checked|lost|missing|wrong)\s+(bag|case)\b",
        r"\bbag\b.{0,60}\b(missing|gone|never|not (here|in|on)|didn'?t|lost|wrong|damaged|smashed|cracked|crushed)",
        r"\b(baggage claim|damage form|carousel|off the belt|tracking page|trace (it|the bag|my bag))\b",
        r"\b(bike|bicycle|surfboard|skis?|snowboard|wheelchair|golf clubs|instrument)\b.{0,50}\b(damaged|broken|bent|crushed|hold)\b",
        r"\bin (the )?(hold|cargo)\b",
        r"\b(manual trace|tracking (frozen|stuck)|tracing)\b",
    ],
    "cancellation_request": [
        r"\b(please|pls|plz)\s+cancel\b(?!\s+(one|the (second|extra|duplicate)))",
        r"\bcancel\s+(it\s+|this\s+|that\s+)?(pls|plz|please)\b",
        r"\b(need|want|wanna|have|got|like|wish|decided|trying)\s+to\s+cancel\b",
        r"^\W*(cancel|cancell?ing)\b",
        r"\b" + HEDGE + r"(?<!i )cancel\s+(my|the|our|this|it|reservation|booking|mine)\b",
        r"\b(can|could|may) (i|we) cancel\b",
        r"\b(i am|i'm|im|we are|we're)\s+cancell?ing\b",
        r"\bhow (do|can|should) (i|we) cancel\b",
        r"\bcancel(l?ing)?\s+(fee|charge|penalty)\b",
        r"\b(if|when) (i|we) cancel\b",
        r"\bfee\b.{0,30}\bcancell?ing\b|\bcancell?ing\b.{0,30}\bfee\b",
    ],
    "out_of_scope": [
        r"\b(unsubscribe|out of office|wrong (person|number)|gift card|affiliate|sponsorship|media kit|ad rates)\b",
        r"\b(podcast|collab|linkedin|my cv|cv attached|sending cv|applying for|raffle|donate)\b",
        r"\b(reply yes|free audit|free demo|employment ref|delete all my data|stop emailing|my shift)\b",
        r"\bwe (translate|fix|build|offer|run a)\b",
        r"\b(press|journalist|reporter|national newspaper|radio station|spokesperson|interview your)\b",
        r"\b(newsletter|vendor|supplier|procurement|catering company)\b",
        r"\b(api|sandbox|developer|webhook|rate limits?)\b",
        r"\b(industry (stat\w*|figures|trends?)|policy figures|writing (a )?piece|for a feature)\b",
    ],
    "payment_dispute": [
        r"\b(charged|taken|billed|debited|deducted|paid|payment|hit|came out|went through|disappeared)\b.{0,50}\b(twice|two times?)\b",
        r"\b(twice|two times?)\b.{0,50}\b(charged|taken|billed|debited|payment|charge)\b",
        r"\bdouble[- ]?(charge|billed|billing)",
        r"\binstal+ments?\b",
        r"\b(card|wallet|account|bank|statement)\b.{0,40}\b(charged|taken|shows|says|hit|gone|debited)\b",
        r"\b(extra|more than)\b.{0,30}\b(card|charged|gone|wallet)\b",
        r"\b(timed out|failed|error)\b.{0,80}\b(charged|money|gone|already|deducted|disappeared|debited)\b",
        r"\b(billed|debited|deducted)\b",
        r"\b(conversion (gap|fee|cost|rate)|exchange rate|converted (at|it|to))\b",
        r"\b(did not|didn'?t|never) (authori[sz]e|make it)\b|\bunauthori[sz]ed\b",
        r"\b(bank transfer|transfer of \d|\d+ (pound|euro|dollar)s? transfer)\b",
        r"\b(charged|billed|take|took|taken)\b.{0,20}\bin (pounds?|euros?|dollars?|usd|gbp|eur)\b",
        r"\b(pounds?|euros?|gbp|eur) (not|instead of) (euros?|pounds?|dollars?|usd|gbp|eur)\b",
        r"\bon my (statement|bank statement)\b|\b(out of|from) my (bank|account)\b",
    ],
    "rebooking_request": [
        r"\b" + HEDGE + r"(move|shift|swap|switch|reschedule|rebook)\s+(my|the|me|it|us)\b",
        r"\b" + HEDGE + r"change (my|the) (dates?|day|flight|room|booking|seat|time|excursion|tour)\b",
        r"\bcan (i|we|u|you) (add|swap|switch|move|shift|pay to go|get one)\b",
        r"\b(new dates|typo (on|in)|misspell\w*|spelled wrong|add (a |her |him )?(return|traveler|more nights|\d+ more))\b",
        r"\b(upgrade|earlier|later) (one|flight|room|check)\b",
        r"\badd(ed)? (a |my |our )?(second driver|2nd driver|driver|guest|traveller|night|nights)\b",
        r"\b(second|2nd) driver\b",
        r"\b(put|give|get|move) me (on|to) the next\b|\bnext (train|service)\b",
        r"\b(\w+day|tue|wed|thu|fri|mon) to (\w+day|tue|wed|thu|fri|mon)\b",
        r"\b(instead|replace it with|rather than)\b.{0,40}\b(same day|same date|same time)\b",
        r"\bsame (date|dates|nights)\b",
    ],
    "refund_claim": [
        r"\bwant\s+(a\s+)?(partial\s+)?refund\b",
        r"\bpartial refund\b",
        r"\brefund(ed)?\s+(the|those|that|me for)\s+(difference|add[- ]?ons?|extras|tours?|portion|part|transfer|hire|room|seat)",
        r"\b(difference|tour cost|add[- ]?on fees?|transfer price|hire fee|seat supplement|transfer fee)\s+back\b",
        r"\b(operator|company|airline)\s+(cancelled|closed)\b",
        r"\bcancelled by (the )?(airline|operator)\b",
        r"\b(not|never|n'?t) (been )?(provided|given|offered|delivered|honou?red)\b",
        r"\b(advertised|listing said|as described|you sold)\b",
        r"\b(overbooked|no car at the counter|never (turned|showed) up for)\b",
        r"\b(refund(ed)?|refundable)\b.{0,40}\b(original fare|unused|tour|portion)\b",
        r"\bmoney back (for|on) (the|this|these|those) (room|difference|extras|tours?|boat|part|add)",
        r"\b(add[- ]?ons?|extras|tours?|difference)\s+refunded\b|\brefund (add[- ]?ons?|extras|tours?)\b",
        r"\bback the money for (these|those|the) (extras|tours?|add)",
        r"\bnever (run|operated|ran)\b",
    ],
    "service_complaint": [
        r"\b(pls|please|plz)\s+(log|flag|record|note)\b|\blog (this|it)\b",
        r"\bon (the )?record\b|\bfor the record\b|\b(put|keep|have) (it|this) on file\b",
        r"\bwritten down\b",
        r"\b(want|like|need|please|pls|plz)\b.{0,30}\b(logged|recorded|escalated|noted)\b",
        r"\bformal complaint\b|\b(make|file) a complaint\b",
        r"\b(cabin )?crew\b",
        r"\b(rude|snappy|ignored|smoking|on his phone|on her phone|shrugged|dismissive|screamed|shouted|interrupted|curt|talked over)\b",
        r"\b(sharp tone|not respectful|disrespect\w*|rolled (her|his) eyes|looking down on|bad manner|attitude)\b",
        r"\bnote (on|about|of) (this|it|that)\b",
    ],
    "visa_entry_question": [
        r"\b(visa|e-?visa|visa on arrival|yellow fever|vaccin\w+|immigration|entry permit)\b",
        r"\bpassports?\b",
        r"\b(do i|does (he|she|it|they)|do we) need\b.{0,40}\b(letter|permit|papers|certificate|form|shots|passport)\b",
        r"\b(health cert|microchip|declare|declar\w+|customs|transit (visa|through|via|passenger)|transiting|layover|stopover)\b",
        r"\b(90[- ]day|letter from (him|her|dad|his|the))\b",
        r"\b(entry|entering|border|citizen\w*)\b",
        r"\b(any|what|which|need\w*) paperwork\b",
        r"\b(shots|injections|jabs)\b",
    ],
}

KEEP = [
    "baggage_claim",
    "cancellation_request",
    "out_of_scope",
    "payment_dispute",
    "rebooking_request",
    "refund_claim",
    "service_complaint",
    "visa_entry_question",
]  # copied from round_3.json "kept" after round 3 (protocol.md step 4)
