# Probe 33 protocol (written 6 December 2026, before any answer was written or scored)

Question: probe 29 used answers written by one author in templates (one fact per claim, no pronouns, no implied claims). Does "split the answer into claims, check each" still beat "check the whole answer" when a second writer (Claude Haiku, a different writer from the first) words the answers, and when later sentences use pronouns or fold a claim into advice?

Data: the 39 groups of round 1 of probe 29 (no claim reused), each with its claim list, its clean context and its bad context (one claim stale or absent). For each group and each of three styles the second writer produces one answer text from the claim list; the same text is paired with the clean context and the bad context, as in probe 29. 39 x 3 x 2 = 234 answers.
Styles: `paraphrase` (free wording and order, joins allowed), `pronoun` (two or more sentences, later sentences refer back with "it", "that fare", "the latter" and so on), `implied` (no claim in a standalone sentence: each is folded into advice or a consequence, keeping its exact number or condition).
The writer also returns each claim as a self-contained sentence (the oracle claims). An answer is kept only if every number of every oracle claim appears in the answer; a rejected group-style is rewritten once and then dropped, and drops are reported.

Scoring: as probe 29 (MiniCheck-RoBERTa-Large, minimum claim score, flag below 0.5): `whole`, `rule` (sentence split), `llm` (Qwen3-1.7B claim list), `gold` (oracle claims). AUROC with a bootstrap over groups.

Predictions, written before scoring: (1) sentence split beats whole answer on `paraphrase` and loses its advantage on `pronoun` and `implied`; (2) the language-model list beats the sentence split on `pronoun` and `implied`, because it can restate the referent. Kill criteria: prediction 1 is dead if the sentence-split-minus-whole AUROC interval on `paraphrase` includes zero; the claim "splitting survives wording it was not tested on" is dead if the best splitter minus whole is below zero with its interval excluding zero on any style.

Limits stated in advance: a second LLM writer is still an LLM; the claims are the 39 first-round Meridian facts; the labels come from construction (the writer is told which claims to state), checked only by the number rule and by reading 20 answers by hand.
