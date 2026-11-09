import re
RULES = {
 "baggage_claim": [r"\b(suitcase|luggage|baggage|bag)\b.*\b(lost|missing|never (arrived|came)|damaged|smashed|trace|didn.?t (arrive|come))", r"\bbaggage claim\b", r"\bbelt\b"],
 "visa_entry_question": [r"\bvisa\b", r"\bpassport\b", r"\bimmigration\b", r"\bentry (requirement|rule|form)", r"\bborder (control|officer)"],
 "cancellation_request": [r"\bcancel(l?ation)?\b.*\b(my|our|the)\b.*\b(trip|booking|package|stay|reservation|tour)\b", r"\bwant to cancel\b", r"\bhow much (do i|would i|will i) lose\b", r"\bcancellation fee\b"],
 "rebooking_request": [r"\b(rebook|reschedule|change (the |my |our )?dates?|move (my|our|the) (trip|booking|flight)|extend|add (a |an )?(night|traveler|person))\b"],
 "payment_dispute": [r"\b(charged|billed|debited)\b.*\b(twice|double|two times|again|extra|wrong|higher)\b", r"\bdouble.?charg", r"\bchargeback\b", r"\bunauthori[sz]ed (charge|payment)"],
 "service_complaint": [r"\brude\b", r"\bhung up on me\b", r"\bcomplain", r"\bno one (called|replied|answered)\b", r"\bunacceptable\b"],
 "refund_claim": [r"\brefund\b.*\b(owed|due|not received|never (got|received)|still waiting)\b", r"\bmoney back\b", r"\bwhere is my refund\b"],
 "out_of_scope": [r"\bunsubscribe\b", r"\bcommission\b", r"\bpartnership\b", r"\bsponsor", r"\bjob (opening|application)\b", r"\bcareers?\b"],
}
COMP = {k:[re.compile(p, re.I|re.S) for p in v] for k,v in RULES.items()}
def apply(text):
    hits = [k for k,ps in COMP.items() if any(p.search(text) for p in ps)]
    return hits  # exactly one hit -> rule decides; else abstain
