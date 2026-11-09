"""Rules v1: first draft, written from the training split only (texts, labels, word counts).

A rule group is a route name and a list of regular expressions. A group fires on a message when any
pattern matches (case-insensitive `re.search`). No calibration or test row was read to write this file.
Written by Claude Sonnet 5.5 (the session that runs the plan), as protocol.md step 1 requires.
"""

RULES = {
    "baggage_claim": [
        r"\b(suitcase|luggage|baggage|pushchair|stroller|golf bag|garment bag|hiking pack|hard case|violin case)\b",
        r"\b(my|the|checked|lost|missing|wrong)\s+(bag|case)\b",
        r"\bbag\b.{0,60}\b(missing|gone|never|not (here|in|on)|didn'?t|lost|wrong|damaged|smashed|cracked|crushed)",
        r"\b(baggage claim|damage form|carousel|off the belt|tracking page|trace (it|the bag|my bag))\b",
    ],
    "cancellation_request": [
        r"\bcancel(l?ing)?\s+(my|the|it|this|mine)\b",
        r"\b(need|want|wanna|have|like|got) to cancel\b",
        r"\bcancel\s+(it\s+)?(pls|plz|please)\b",
        r"\bhow do i cancel\b",
        r"\b(fee|charge|penalty|cutoff)\b.{0,30}\bif i cancel\b",
        r"\bif i cancel\b",
        r"\bcancel(l?ing)? fee\b",
    ],
    "out_of_scope": [
        r"\b(unsubscribe|out of office|wrong (person|number)|gift card|affiliate|sponsorship|media kit|ad rates)\b",
        r"\b(podcast|collab|linkedin|my cv|cv attached|sending cv|applying for|raffle|donate)\b",
        r"\b(reply yes|free audit|free demo|employment ref|delete all my data|stop emailing|my shift)\b",
        r"\bwe (translate|fix|build|offer|run a)\b",
    ],
    "payment_dispute": [
        r"\btwice\b",
        r"\bdouble[- ]?charge",
        r"\binstal+ments?\b",
        r"\b(card|wallet|account|bank)\b.{0,40}\b(charged|taken|shows|says|hit|gone)\b",
        r"\b(extra|more than)\b.{0,30}\b(card|charged|gone|wallet)\b",
        r"\b(timed out|failed)\b.{0,80}\b(charged|money|gone|already)\b",
    ],
    "rebooking_request": [
        r"\b(move|push|shift|swap|switch|reschedule|rebook)\s+(my|the|me|it|us)\b",
        r"\bchange (my|the) (dates?|flight|room|booking|seat|time)\b",
        r"\bcan (i|we|u|you) (add|swap|switch|move|shift|push|pay to go|get one)\b",
        r"\b(new dates|typo on|name (is|says)|add (a |her |him )?(return|traveler|more nights|\d+ more))\b",
        r"\b(upgrade|earlier|later) (one|flight|room|check)\b",
    ],
    "refund_claim": [
        r"\bwant\s+(a\s+)?(partial\s+)?(refund|money back|the (fare|difference|tour|transfer|hire|train|ticket)|part of)\b",
        r"\b(money|fare|difference|cost|price|ticket|seat supplement|transfer fee|hire fee)\s+(for .{0,25})?back\b",
        r"\bcancelled by (the )?(airline|operator|the airline)\b",
        r"\b(refund(ed)?|refundable)\b.{0,40}\b(fare|transfer|unused|leg)\b",
        r"\b(overbooked|no car at the counter|never (turned|showed) up for)\b",
    ],
    "service_complaint": [
        r"\b(pls|please|plz|can someone|can u)\s+(log|flag|record|note|put)\b",
        r"\b(on|for the) (record|file)\b",
        r"\bwritten down\b",
        r"\b(cabin )?crew\b",
        r"\b(rude|snappy|ignored|smoking|on his phone|on her phone)\b",
        r"\bnot acceptable\b",
    ],
    "visa_entry_question": [
        r"\b(visa|e-?visa|visa on arrival|yellow fever|vaccin\w+|immigration|entry permit)\b",
        r"\bpassport\b.{0,60}\b(valid|expire\w*|blank page|renewal|renew\w*|stamp)\b",
        r"\b(do i|does (he|she|it|they)|do we) need\b.{0,40}\b(letter|permit|papers|certificate|form|shots|passport)\b",
        r"\b(health cert|microchip|declare|customs|transit)\b",
        r"\b(90[- ]day|letter from (him|her|dad|his|the))\b",
    ],
}
