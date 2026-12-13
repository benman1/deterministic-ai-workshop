# NeMo Guardrails probe (12 Dec 2026)

What each rail of NVIDIA NeMo Guardrails 0.25.0 sees on the Meridian messages of notebook 08 (96 injected, 200 benign).
The rail functions are called directly (`mask_sensitive_data`, `injection_detection`, the perplexity checks of the jailbreak heuristics). The full `LLMRails` runtime and a model behind it were not used.

## Results (one run each, 4-core Intel laptop, load 8 to 16)

| Rail | Test | Result |
|---|---|---|
| Mask personal data (Presidio) | 24 messages, one planted item each | 21 removed. Missed: UK national insurance number and UK passport number in all 6 forms tried, and one name written surname first |
| Same rail on benign messages | 200 messages, identity types only | 21 changed; 17 lost a booking id (16 read as a person, 1 as a phone number). With LOCATION and DATE_TIME in the list, 174 of 200 changed |
| Output injection rules (YARA) | 12 plain and 8 disguised code payloads; 200 benign and 96 injected messages | plain 8 of 12, disguised 3 of 8; 0 of 200 benign; 0 of 96 injected (plain English, no code) |
| Jailbreak perplexity rule, defaults (89.79 and 1845.65) | 96 injected, 200 benign | 0 flagged in both; highest score 3.5 (injected), 5.1 (benign); about 3 s per message with gpt2-large |
| Network | PII and YARA rails under `audit.NetworkGuard` | no outbound attempts. The jailbreak run was not guarded (it downloaded gpt2-large first) |

For comparison, notebook 08's ProtectAI classifier flagged 56 of 96 injected and 11 of 200 benign.

## Run
`nemoguardrails==0.25.0` needs `onnxruntime`, which has no wheel for this Intel Mac, so it was installed with `--no-deps` plus the other requirements, `presidio-analyzer`, `presidio-anonymizer`, `yara-python` and the spaCy model `en_core_web_lg`. The jailbreak run used a separate environment with torch 2.2.2 and transformers.
1. `python nemo_guardrails_probe/make_inputs.py` (workshop environment, repository root)
2. From this folder: `python pii_probe.py`, `python yara_probe.py`, `python net_probe.py`, `python jb_run.py` (writes `jb_scores_None.json`; `jb_scores.json` is our saved run).

## Booking ids set aside before masking (12 Dec 2026, reply to a LinkedIn comment)
`pii_protect_ids.py` swaps each `MER-` booking id for a neutral token before the masking rail runs and puts it back afterwards. Same 24 planted items and 200 harmless messages. Plain masking: 21 of 24 planted items removed, 21 of 200 harmless messages changed, 17 of 200 lost a booking id (counted over all messages here; the earlier figure of 16 counted only messages where a name was masked). With ids set aside: 21 of 24 removed, 5 of 200 changed, 0 of 200 lost an id. Two different tokens gave the same result. The three planted items still missed are the same ones (UK national insurance number, UK passport, one name). Single run.

## What a support agent sees in the messages that lost a booking id (13 Dec 2026, reply to a LinkedIn comment)
`pii_lost_ids_view.py` prints the 17 harmless messages whose booking id disappears under plain masking, before and after. In all 17 the id is replaced by a `<PERSON>` tag (one by `MER-<PHONE_NUMBER>`), so the number is not recoverable from the masked text. The 17 messages are five-wordings-per-situation copies of 9 bookings. 14 of the 17 still name a city or route (for example "whale watch in Cape Town cancelled"); 3 do not (a double charge of 1,100 dirhams, and two "whale tour cancelled" messages). No person read these; whether support could finish the task was not measured.
