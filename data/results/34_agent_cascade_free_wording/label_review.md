# Label review (6 December 2026, before any arm was scored)

The large model's answers (942 decisions on 394 free-wording messages, none unparsed) disagreed with the gold labels on 32: 3 of 154 booking decisions, 26 of 394 reasons, 3 of 394 date disputes. I read all 32 messages. No label was changed.

- 26 reason disagreements: all have gold `not_stated` and the large model answered `customer`. The messages ask for a refund or a cancellation without giving a reason ("I need to cancel my trip", "please cancel and refund that one"). The writer followed the specification (no reason hinted), and the label is correct under the task definition; the large model reads a request to cancel as the customer's own choice. This is an ambiguity in the label design that free wording exposes: phrase-bank messages for `customer` always carried a reason clause, so the two classes never looked alike.
- 3 booking disagreements (test-10, test-55, test-107): the message names the booking to refund first and says to leave the other alone; the large model answered `second`. Model errors.
- 3 date-dispute disagreements (test-110, test-130, test-221): the message says the date does not match; the large model answered `no`. Model errors.
