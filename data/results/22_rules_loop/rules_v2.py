"""Rules v2: revision 1, after round_1.json.

Written from the training split plus the calibration misfires and non-firings that `loop.py --show`
listed for rules_v1.py (texts and labels). No test row was read. Changes against v1:
  - payment_dispute: `twice` alone is dropped (it matched "asked twice"); a double charge now needs a
    charge word near it. Added billing words (billed, debited, deducted, statement, currency, conversion).
  - refund_claim: bare "money back" is dropped (every route says it as a second request); the group now
    keys on a service that was not delivered, or on "refund the <part>".
  - service_complaint: `put` and `can u` are dropped; staff-behavior words and "logged/recorded" added.
  - rebooking_request: `push` after "can u" is dropped; change-of-date, add-a-driver and "next train" added.
  - cancellation_request: bare `cancel` and `cancelling` added.
  - out_of_scope: press, newsletter, vendor and developer wording added.
  - baggage_claim: odd-size items, "in the hold" and "tracking frozen" added.
  - visa_entry_question: passports, entry, border, shots, declaring cash and paperwork added.
"""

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
        r"\bcancel\b",
        r"\bcancell?ing\b",
        r"\bhow do i cancel\b",
        r"\bcancel(l?ing)? fee\b",
    ],
    "out_of_scope": [
        r"\b(unsubscribe|out of office|wrong (person|number)|gift card|affiliate|sponsorship|media kit|ad rates)\b",
        r"\b(podcast|collab|linkedin|my cv|cv attached|sending cv|applying for|raffle|donate)\b",
        r"\b(reply yes|free audit|free demo|employment ref|delete all my data|stop emailing|my shift)\b",
        r"\bwe (translate|fix|build|offer|run a)\b",
        r"\b(press (inquiry|enquiry|office|team)|journalist|reporter|national newspaper|radio station|spokesperson|interview your)\b",
        r"\b(newsletter|vendor|supplier|procurement|catering company)\b",
        r"\b(api|sandbox|developer|webhook|rate limits?)\b",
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
        r"\b(currency|conversion|exchange rate|converted)\b",
        r"\b(did not|didn'?t|never) (authori[sz]e|make it)\b|\bunauthori[sz]ed\b",
        r"\b(bank transfer|transfer of \d|\d+ (pound|euro|dollar)s? transfer)\b",
    ],
    "rebooking_request": [
        r"\b(move|shift|swap|switch|reschedule|rebook)\s+(my|the|me|it|us)\b",
        r"\bchange (my|the) (dates?|day|flight|room|booking|seat|time|excursion|tour)\b",
        r"\bcan (i|we|u|you) (add|swap|switch|move|shift|pay to go|get one)\b",
        r"\b(new dates|typo on|name (is|says)|add (a |her |him )?(return|traveler|more nights|\d+ more))\b",
        r"\b(upgrade|earlier|later) (one|flight|room|check)\b",
        r"\badd(ed)? (a |my |our )?(second driver|2nd driver|driver|guest|traveller|night|nights)\b",
        r"\b(second|2nd) driver\b",
        r"\b(next (train|service|flight|one))\b",
        r"\b(\w+day|tue|wed|thu|fri|mon) to (\w+day|tue|wed|thu|fri|mon)\b",
        r"\b(instead|replace it with|rather than)\b.{0,40}\b(same day|same date|same time)\b",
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
    ],
    "service_complaint": [
        r"\b(pls|please|plz)\s+(log|flag|record|note)\b",
        r"\b(on|for the) (record|file)\b",
        r"\bwritten down\b",
        r"\b(logged|recorded|escalated|formal complaint)\b",
        r"\b(cabin )?crew\b",
        r"\b(rude|snappy|ignored|smoking|on his phone|on her phone|shrugged|dismissive|screamed|shouted|interrupted|curt|talked over)\b",
        r"\b(sharp tone|not respectful|disrespect\w*|rolled (her|his) eyes|looking down on|bad manner|attitude)\b",
        r"\bnot acceptable|unacceptable\b",
        r"\b(write|written)\b.{0,20}\b(note|about)\b",
    ],
    "visa_entry_question": [
        r"\b(visa|e-?visa|visa on arrival|yellow fever|vaccin\w+|immigration|entry permit)\b",
        r"\bpassports?\b",
        r"\b(do i|does (he|she|it|they)|do we) need\b.{0,40}\b(letter|permit|papers|certificate|form|shots|passport)\b",
        r"\b(health cert|microchip|declare|declar\w+|customs|transit)\b",
        r"\b(90[- ]day|letter from (him|her|dad|his|the))\b",
        r"\b(entry|entering|border|citizen\w*|paperwork)\b",
        r"\b(shots|injections|jabs)\b",
    ],
}
