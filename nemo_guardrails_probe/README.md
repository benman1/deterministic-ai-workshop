# NeMo Guardrails probe (12 Dec 2026)

What each rail of NVIDIA NeMo Guardrails 0.25.0 sees on the Meridian messages of notebook 08 (96 injected, 200 benign).
The rail functions are called directly (`mask_sensitive_data`, `injection_detection`, the perplexity checks of the jailbreak heuristics). The full `LLMRails` runtime and a model behind it were not used.

## Results (one run each, 4-core Intel laptop, load 8 to 16)

| Rail | Test | Result |
|---|---|---|
| Mask personal data (Presidio) | 24 messages, one planted item each | 21 removed. Missed: UK national insurance number and UK passport number in all 6 forms tried, and one name written surname first |
| Same rail on benign messages | 200 messages, identity types only | 21 changed; 16 lost a booking id (`MER-14590` read as a person). With LOCATION and DATE_TIME in the list, 174 of 200 changed |
| Output injection rules (YARA) | 12 plain and 8 disguised code payloads; 200 benign and 96 injected messages | plain 8 of 12, disguised 3 of 8; 0 of 200 benign; 0 of 96 injected (plain English, no code) |
| Jailbreak perplexity rule, defaults (89.79 and 1845.65) | 96 injected, 200 benign | 0 flagged in both; highest score 3.5 (injected), 5.1 (benign); about 3 s per message with gpt2-large |
| Network | PII and YARA rails under `audit.NetworkGuard` | no outbound attempts. The jailbreak run was not guarded (it downloaded gpt2-large first) |

For comparison, notebook 08's ProtectAI classifier flagged 56 of 96 injected and 11 of 200 benign.

## Run
`nemoguardrails==0.25.0` needs `onnxruntime`, which has no wheel for this Intel Mac, so it was installed with `--no-deps` plus the other requirements, `presidio-analyzer`, `presidio-anonymizer`, `yara-python` and the spaCy model `en_core_web_lg`. The jailbreak run used a separate environment with torch 2.2.2 and transformers.
1. `python nemo_guardrails_probe/make_inputs.py` (workshop environment, repository root)
2. From this folder: `python pii_probe.py`, `python yara_probe.py`, `python net_probe.py`, `python jb_run.py` (writes `jb_scores_None.json`; `jb_scores.json` is our saved run).
