# Rule-writing loop: rules written by an LLM, test split scored once

This compares probe 20 (one rule draft, `data/results/20_rules_before_model/results.json`) with this run (`results.json` here), on the same 200 test messages. The encoder is the bge-small logistic regression fit on the training split.

| Run | Rule groups kept | Test messages answered by a rule | Right among those | Encoder alone, right of 200 | Rules then encoder, right of 200 | Revision rounds used |
|---|---|---|---|---|---|---|
| Probe 20 | 4 | 24 of 200 | 22 (no interval recorded) | 194 | 193 | none (one draft) |
| This run | 8 | 95 of 200 | 90 (Wilson 0.883 to 0.977) | 194 | 192 | 2 |

- This run used 2 revision rounds: `round_1.json` led to `rules_v2.py`, and `round_2.json` led to `rules_final.py`. `round_3.json` only scores the frozen file for the keep rule.
- Rules then encoder against the encoder alone, exact McNemar test on the messages where the two disagree: b 1 (right only with rules), c 3 (right only with the encoder), p 0.625. Probe 20 ran no such test.
- The rows are not like for like. Probe 20 kept groups by training precision and answered when exactly one of all groups fired. This run keeps groups by calibration precision and answers when exactly one kept group fires (see `protocol.md`).
- Probe 20 already scored a different rule list on this test split, so the split was not untouched. The Wilson interval is a 95% interval for a proportion. A scenario is the set of five generated variants of one customer situation.

## What it shows and what it does not

On the 200 test messages the rule list answered 95 and got 90 right, where the single draft in probe 20 answered 24 and got 22 right, but rules then encoder got 192 right against 194 for the encoder alone (b 1, c 3, p 0.625), so a longer rule list answered more messages and did not beat the encoder. The calibration precision was optimistic because the author read those misfires (183 of 184 right on calibration against 90 of 95 on test), and this is one author model and one test set of generated variants of 40 scenarios, so it says nothing about other authors, other rule styles or real traffic. Test errors that come from one scenario count once: the 5 wrong rule answers come from 3 scenarios and the 4 discordant messages from 3 scenarios, so the Wilson interval and the McNemar p-value treat 200 messages as independent when the evidence is closer to 40 scenarios, and both are too narrow.
