# Probe 37: topic shares in ACL Anthology main-track papers, 2016 to 2026

Written 8 December 2026 before any count was made. Question: did the share of papers on parsing, named entity recognition, sentiment and machine translation fall, and the share on large language models rise, in the main tracks of ACL, EMNLP, NAACL and EACL, and when? The research dossier (`research/nlp-after-llms.md` in the book directory) found no published 2018 to 2026 share series for these topics.

**Data.** `anthology+abstracts.bib.gz` from https://aclanthology.org/anthology+abstracts.bib.gz, downloaded 8 December 2026. Anthology materials from 2016 on are CC BY 4.0 (https://aclanthology.org/info/copyright/). The file is not committed (47 MB); `MANIFEST.md` holds its size, SHA-256 and source.

**Papers counted ("main track").** Entries of type inproceedings whose Anthology URL identifier is:
- 2020 and later: `YYYY.<venue>-<track>.N` with venue in {acl, emnlp, naacl, eacl} and track in {main, long, short}.
- 2016 to 2019: `P`, `N` or `E` volumes numbered 1 or 2 (long and short papers) and `D` volume 1, in the years each venue met (P16 to P19, N16 to N19, E17 and E17 only for EACL, D16 to D19).
- Findings papers (`findings-*`) are excluded from the main series and counted in a second series (main plus Findings, 2020 and later) as a sensitivity check.
The year is the identifier year, not the bib `year` field.

**Topic rule.** A paper belongs to a topic if the regular expression matches its title or abstract, case-insensitive. A paper can belong to several topics. Patterns are fixed here:
- parsing: `\b(pars(ing|er|ers)|treebanks?|dependency tree|constituency|syntactic tree)`
- ner: `named[- ]entit(y|ies)|\bNER\b|entity recogni`
- sentiment: `sentiment|opinion mining`
- mt: `machine translation|\bNMT\b|\bSMT\b`
- llm: `large language models?|\bLLMs?\b|ChatGPT|\bGPT-?[34]|instruction[- ]tun|in-context learning|chain[- ]of[- ]thought`
- pretrained: `\bBERT\b|RoBERTa|pre-?trained language model`
Share = matching papers / main-track papers with an abstract in that year, with a Wilson 95% interval.

**Predictions (written now).** (1) The llm share is under 1% before 2022 and above 20% in 2025. (2) The parsing share in 2025 is under half its 2018 value. (3) ner, sentiment and mt shares are lower in 2025 than in 2018. (4) pretrained peaks in 2020 to 2022.

**Kill criteria.** (a) A year with fewer than 90% of its main-track papers carrying an abstract is reported on titles only and flagged. (b) A prediction that fails is reported as failed.

**Limits stated in advance.** English keywords in titles and abstracts: a paper that uses a parser as a tool counts as parsing; a paper on LLMs for parsing counts in both. Share of papers is not share of effort or of citations. 2026 is partial: only venues already in the Anthology.
