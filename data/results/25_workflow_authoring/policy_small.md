# Meridian refund policy

A customer asks for a refund. Three facts about the booking decide the outcome:

- days: the number of days before departure when the customer asks (a whole number, 0 to 365)
- flex: whether the fare is a flexible fare (true) or a standard fare (false)
- airline: whether the airline canceled the flight (true) or the customer canceled the booking (false)

The outcome is one of three words: full (the whole fare is refunded), partial (half the fare is refunded) or deny (nothing is refunded).

## Verification

Before any rule below applies, the customer must be verified. A customer who is not verified reaches no outcome at all: not full, not partial and not deny. The request is escalated to a person.

## Rules for a verified customer

The rule names are copied from `07_policy_check.ipynb`.

R1 airline cancelled: refund in full
R2 flexible fare, 2+ days out: refund in full
R3 standard fare, 14+ days out: refund in full
R4 standard fare, 2 to 13 days out: half
R5 under 2 days out, customer cancelled: none

## Reading the rules

- R1 applies whatever the fare and the number of days.
- R2, R3, R4 and R5 apply only when the customer canceled the booking, that is, when the airline did not cancel the flight.
- R5 applies to every fare. A flexible fare 0 or 1 days out gets none.
- "2+ days out" means 2 days or more. "14+ days out" means 14 days or more. "Under 2 days out" means 0 or 1 days.
- "Half" is the outcome partial. "None" is the outcome deny.
